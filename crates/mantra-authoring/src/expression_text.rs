//! The text form of an expression (issue #59): what a command line takes and what `mantra model
//! show` prints. It is an input and a view, never a stored form: the package holds the typed
//! graph, and nothing in the grammar carries this text.
//!
//! ```text
//! expr    := sum
//! sum     := prod (("+" | "-") prod)*        ; a "+" chain is one n-ary add, "-" is binary subtract
//! prod    := unary (("*" | "/") unary)*      ; a "*" chain is one n-ary multiply, "/" is binary divide
//! unary   := "-" unary | power               ; negate — except "-" glued to a digit, a negative constant
//! power   := atom ("^" unary)?               ; right-associative pow
//! atom    := number | ident | ident "(" args ")" | "(" expr ")" | keyword
//! args    := (arg ("," arg)*)? ; arg := expr | ident "=" value
//! value   := expr | string | "[" (value ("," value)*)? "]"
//! keyword := prediction | observation | lloq | uloq | lag | has_lag | dt
//! ; the event time is a call with its unit, `time(h)` (issue #303)
//! ```
//!
//! A bare identifier is resolved against the model's declarations ([`Declarations`]): a population
//! parameter, a random effect, an individual parameter, a covariate or a `generic_ode` state. A
//! name declared in none of those classes, or in more than one, is refused naming them, and the
//! explicit leaf forms `fixed(X)`, `random_effect(X)`, `individual(X)`, `covariate(X)`, `state(X)`
//! always work. Every other node is written as a call, `op(positional…, field=value…)`, with the
//! field names of the grammar itself (`condition(WT, less_than=70, then=1, otherwise=0)`,
//! `omega(IIV, ETA_CL, ETA_V, form=variance)`). The node table [`NODES`] is held equal to the
//! generated schema by a test, and a call's keys are checked against it here, so a wrong key is
//! named at its column with the node's fields (the grammar refuses it too, with less to say).
//!
//! The printer is the parser's inverse: `parse(print(e)) == e` for every expression, with minimal
//! parentheses by precedence, a same-operator child of an n-ary node always parenthesised (so a
//! nested `add` stays nested), and numbers written as serde_json writes them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use mantra_model::Expression;
use serde_json::{json, Map, Value};

/// What a field of a node holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    /// One expression.
    Expression,
    /// A list of expressions.
    Expressions,
    /// A number, a string, or a list of those.
    Scalar,
    /// A UCUM unit (issue #303): written as its symbol (`time(h)`, `time("1/h")`), held as
    /// `{"symbol": ...}`.
    Unit,
    /// A clock's anchor (issue #303): written as a call on its kind with keyed scalar fields
    /// (`dose(basis=record, administration=iv)`, `reset(compartments=all)`, `state_start`), held
    /// as `{"kind": ..., ...}`.
    Anchor,
    /// A clock's selection (issue #303): a word (`last`, `first`, `next`) or an anchor's position
    /// from 1 (`2`), held as the word or `{"index": n}`.
    Select,
    /// A `select`'s smoothing window (issue #303, Stage 5): written `window(width=2, unit=h)`,
    /// held as `{"width": 2, "unit": {"symbol": "h"}}`.
    Smoothing,
    /// A delayed read's constant lag (issue #22): a number (`lag=1.5`, held as
    /// `{"source": "literal", "value": 1.5}`) or a population parameter's id (`lag=TAU`, held as
    /// `{"source": "fixed", "id": "TAU"}`).
    Lag,
}

/// One expression node: its `op`, the fields a call may give positionally (in order), and every
/// field with what it holds.
#[derive(Debug, Clone, Copy)]
pub struct Node {
    pub op: &'static str,
    pub positional: &'static [&'static str],
    pub fields: &'static [(&'static str, FieldKind)],
}

use FieldKind::{
    Anchor as A, Expression as E, Expressions as Es, Lag as L, Scalar as S, Select as Sel,
    Smoothing as Sm, Unit as U,
};

macro_rules! unary {
    ($op:literal) => {
        Node {
            op: $op,
            positional: &["arg"],
            fields: &[("arg", E)],
        }
    };
}

macro_rules! leaf {
    ($op:literal) => {
        Node {
            op: $op,
            positional: &["id"],
            fields: &[("id", S)],
        }
    };
}

/// Every expression node of the grammar.
pub const NODES: &[Node] = &[
    Node {
        op: "constant",
        positional: &["value"],
        fields: &[("value", S)],
    },
    leaf!("fixed"),
    leaf!("random_effect"),
    leaf!("individual"),
    leaf!("state"),
    // A state's value one constant lag ago (issue #22): `delayed(Central, lag=TAU, unit=h)`.
    Node {
        op: "delayed",
        positional: &["state"],
        fields: &[("state", S), ("lag", L), ("unit", U)],
    },
    Node {
        op: "prediction",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "observation",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "lloq",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "uloq",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "lag",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "has_lag",
        positional: &[],
        fields: &[],
    },
    Node {
        op: "dt",
        positional: &[],
        fields: &[],
    },
    leaf!("summary"),
    leaf!("has_summary"),
    leaf!("record_value"),
    leaf!("has_record_value"),
    leaf!("covariate"),
    Node {
        op: "time",
        positional: &["unit"],
        fields: &[("unit", U)],
    },
    Node {
        op: "time_since",
        positional: &["anchor"],
        fields: &[("anchor", A), ("select", Sel), ("side", S), ("unit", U)],
    },
    Node {
        op: "time_until",
        positional: &["anchor"],
        fields: &[("anchor", A), ("select", Sel), ("side", S), ("unit", U)],
    },
    Node {
        op: "has_time_anchor",
        positional: &["clock"],
        fields: &[("clock", E)],
    },
    Node {
        op: "conversion_factor",
        positional: &["from", "to"],
        fields: &[("from", U), ("to", U)],
    },
    // The readable form of a switch at a model-computed instant (issue #194).
    Node {
        op: "model_event_reached",
        positional: &["rule", "ordinal"],
        fields: &[("rule", S), ("ordinal", S)],
    },
    Node {
        op: "nominal_time",
        positional: &["unit"],
        fields: &[("unit", U)],
    },
    Node {
        op: "regimen_cycle_time",
        positional: &["series"],
        fields: &[("series", S), ("unit", U)],
    },
    Node {
        op: "calendar",
        positional: &["projection"],
        fields: &[("projection", S), ("unit", U)],
    },
    Node {
        op: "phase",
        positional: &["clock"],
        fields: &[("clock", E), ("period", S), ("origin", S), ("range", S)],
    },
    leaf!("has_covariate_occurred"),
    // A processed value (issue #317), named by its id.
    leaf!("processed"),
    leaf!("has_processed"),
    // A model event register and an endpoint's assessment, read by rules (issue #326).
    leaf!("register"),
    Node {
        op: "assessed",
        positional: &["endpoint"],
        fields: &[("endpoint", S)],
    },
    Node {
        op: "categorical_covariate_equals",
        positional: &["id", "value"],
        fields: &[("id", S), ("value", S)],
    },
    Node {
        op: "mixture_class_equals",
        positional: &["mixture", "class"],
        fields: &[("mixture", S), ("class", S)],
    },
    Node {
        op: "omega",
        positional: &["block", "row", "col"],
        fields: &[("block", S), ("row", S), ("col", S), ("form", S)],
    },
    Node {
        op: "sigma",
        positional: &["id"],
        fields: &[("id", S), ("form", S)],
    },
    Node {
        op: "add",
        positional: &[],
        fields: &[("args", Es)],
    },
    Node {
        op: "subtract",
        positional: &["left", "right"],
        fields: &[("left", E), ("right", E)],
    },
    Node {
        op: "multiply",
        positional: &[],
        fields: &[("args", Es)],
    },
    Node {
        op: "divide",
        positional: &["numerator", "denominator"],
        fields: &[("numerator", E), ("denominator", E)],
    },
    unary!("exp"),
    unary!("log"),
    unary!("sin"),
    unary!("cos"),
    unary!("tan"),
    unary!("asin"),
    unary!("acos"),
    unary!("atan"),
    unary!("sinh"),
    unary!("cosh"),
    unary!("tanh"),
    unary!("asinh"),
    unary!("acosh"),
    unary!("atanh"),
    unary!("logit"),
    unary!("expit"),
    unary!("lgamma"),
    unary!("digamma"),
    unary!("trigamma"),
    unary!("log1p"),
    unary!("expm1"),
    unary!("erf"),
    unary!("log_ndtr"),
    Node {
        op: "lbeta",
        positional: &["left", "right"],
        fields: &[("left", E), ("right", E)],
    },
    Node {
        op: "lgamma_p",
        positional: &["a", "x"],
        fields: &[("a", E), ("x", E)],
    },
    Node {
        op: "lgamma_q",
        positional: &["a", "x"],
        fields: &[("a", E), ("x", E)],
    },
    Node {
        op: "lgamma_ix",
        positional: &["x", "a", "b"],
        fields: &[("x", E), ("a", E), ("b", E)],
    },
    Node {
        op: "ln_lgamma_p",
        positional: &["a", "x"],
        fields: &[("a", E), ("x", E)],
    },
    Node {
        op: "ln_lgamma_q",
        positional: &["a", "x"],
        fields: &[("a", E), ("x", E)],
    },
    Node {
        op: "ln_lgamma_ix",
        positional: &["x", "a", "b"],
        fields: &[("x", E), ("a", E), ("b", E)],
    },
    Node {
        op: "ln_skew_normal_cdf",
        positional: &["z", "alpha"],
        fields: &[("z", E), ("alpha", E)],
    },
    Node {
        op: "logsumexp",
        positional: &[],
        fields: &[("args", Es)],
    },
    Node {
        op: "linear_algebra",
        positional: &[],
        fields: &[
            ("function", S),
            ("n", S),
            ("matrix", Es),
            ("vector", Es),
            ("index", S),
            ("row", S),
            ("col", S),
        ],
    },
    // A network call (issue #56): `network(EFF, [WT, AGE], EFFECT)`.
    Node {
        op: "network",
        positional: &["network", "inputs", "output"],
        fields: &[("network", S), ("inputs", Es), ("output", S)],
    },
    Node {
        op: "select",
        positional: &[],
        fields: &[
            ("cmp", S),
            ("lhs", E),
            ("rhs", E),
            ("then", E),
            ("otherwise", E),
            ("smoothing", Sm),
        ],
    },
    Node {
        op: "condition",
        positional: &["test_value"],
        fields: &[
            ("test_value", E),
            ("less_than", S),
            ("less_than_or_equal_to", S),
            ("greater_than", S),
            ("greater_than_or_equal_to", S),
            ("equal_to", S),
            ("not_equal_to", S),
            ("then", E),
            ("otherwise", E),
        ],
    },
    Node {
        op: "categorical_select",
        positional: &[],
        fields: &[
            ("covariate", S),
            ("cmp", S),
            ("value", S),
            ("then", E),
            ("otherwise", E),
        ],
    },
    Node {
        op: "categorical_condition",
        positional: &[],
        fields: &[
            ("covariate", S),
            ("equal_to", S),
            ("not_equal_to", S),
            ("then", E),
            ("otherwise", E),
        ],
    },
    Node {
        op: "mixture_select",
        positional: &[],
        fields: &[("mixture", S), ("class", S), ("then", E), ("otherwise", E)],
    },
    Node {
        op: "mixture_condition",
        positional: &[],
        fields: &[
            ("mixture", S),
            ("equal_to", S),
            ("not_equal_to", S),
            ("then", E),
            ("otherwise", E),
        ],
    },
    unary!("sqrt"),
    unary!("abs"),
    unary!("negate"),
    unary!("softplus"),
    unary!("relu"),
    Node {
        op: "pow",
        positional: &["base", "exponent"],
        fields: &[("base", E), ("exponent", E)],
    },
    Node {
        op: "min",
        positional: &["left", "right"],
        fields: &[("left", E), ("right", E)],
    },
    Node {
        op: "max",
        positional: &["left", "right"],
        fields: &[("left", E), ("right", E)],
    },
    Node {
        op: "transformed_random_effect",
        positional: &["effect", "transformed"],
        fields: &[("effect", S), ("transformed", E)],
    },
    Node {
        op: "box_cox",
        positional: &["lambda", "arg"],
        fields: &[("lambda", E), ("arg", E)],
    },
];

/// The leaves written as a bare word.
pub const KEYWORDS: &[&str] = &[
    "prediction",
    "observation",
    "lloq",
    "uloq",
    "lag",
    "has_lag",
    "dt",
];

/// The node called `op`, where the grammar has one.
pub fn node(op: &str) -> Option<&'static Node> {
    NODES.iter().find(|n| n.op == op)
}

// ---- declarations ---------------------------------------------------------------------------

/// The class a bare identifier resolves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LeafClass {
    Parameter,
    RandomEffect,
    Individual,
    Covariate,
    State,
}

impl LeafClass {
    /// The expression `op` of this class's leaf.
    pub fn op(self) -> &'static str {
        match self {
            Self::Parameter => "fixed",
            Self::RandomEffect => "random_effect",
            Self::Individual => "individual",
            Self::Covariate => "covariate",
            Self::State => "state",
        }
    }

    fn word(self) -> &'static str {
        match self {
            Self::Parameter => "a population parameter",
            Self::RandomEffect => "a random effect",
            Self::Individual => "an individual parameter",
            Self::Covariate => "a covariate",
            Self::State => "a state",
        }
    }
}

/// What a model declares, by class: what a bare identifier is looked up in.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Declarations {
    pub parameters: BTreeSet<String>,
    pub random_effects: BTreeSet<String>,
    pub individuals: BTreeSet<String>,
    /// Declared covariates (`covariates`, `interface.inputs`, a group level's covariate) and every
    /// covariate an expression of the model already reads.
    pub covariates: BTreeSet<String>,
    /// The `generic_ode` component's compartments, or a closed-form component's state names
    /// (`central`, `depot`, `peripheral_1`, ...: the `generic_ode` it solves, issue #396), which
    /// an output port reads.
    pub states: BTreeSet<String>,
    /// Mixtures a class choice may be written over by name, each with its classes in order:
    /// `PHENOTYPE(EM = CL_EM, PM = CL_PM)` for `mixture_select` (issue #503). None unless a front
    /// end names them, so `mantra model` writes the node itself.
    pub mixtures: BTreeMap<String, Vec<String>>,
}

impl Declarations {
    /// The declarations of a scientific model, read from its serialized form so every position the
    /// grammar has is covered by shape, not by field.
    pub fn of_model(model: &mantra_model::ScientificModel) -> Self {
        let value = serde_json::to_value(model).expect("a model serializes");
        Self::of_value(&value)
    }

    /// The declarations of a scientific model's JSON object.
    pub fn of_value(model: &Value) -> Self {
        /// A closed-form component's state names: the compartments of the `generic_ode` its
        /// lowering writes. None where the model does not load or the lowering refuses it.
        fn closed_form_states(model: &Value) -> Vec<String> {
            serde_json::from_value::<mantra_model::ScientificModel>(model.clone())
                .ok()
                .and_then(|model| mantra_model::composition::lower::lower_model(&model).ok())
                .into_iter()
                .flat_map(|(lowered, _)| lowered.components)
                .flat_map(|component| match component {
                    mantra_model::StructuralComponent::GenericOde { compartments, .. } => {
                        compartments.into_iter().map(|state| state.0).collect()
                    }
                    _ => Vec::new(),
                })
                .collect()
        }
        fn ids(list: &Value, key: &str) -> BTreeSet<String> {
            list.as_array()
                .into_iter()
                .flatten()
                .filter_map(|e| e.get(key).and_then(Value::as_str).map(String::from))
                .collect()
        }
        let mut out = Self {
            parameters: ids(&model["parameters"], "id"),
            individuals: ids(&model["individual_parameters"], "id"),
            covariates: ids(&model["covariates"], "id"),
            ..Self::default()
        };
        for block in model["random_effects"].as_array().into_iter().flatten() {
            for effect in block["effects"].as_array().into_iter().flatten() {
                if let Some(id) = effect.as_str() {
                    out.random_effects.insert(id.to_string());
                }
            }
            if let Some(id) = block["level"]["group"]["covariate"].as_str() {
                out.covariates.insert(id.to_string());
            }
        }
        for input in model["interface"]["inputs"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(id) = input["covariate"].as_str() {
                out.covariates.insert(id.to_string());
            }
        }
        for component in model["components"].as_array().into_iter().flatten() {
            if component["kind"] == "generic_ode" {
                for state in component["compartments"].as_array().into_iter().flatten() {
                    if let Some(id) = state.as_str() {
                        out.states.insert(id.to_string());
                    }
                }
                // An algebraic variable (issue #22) is read by `state` leaves too.
                for variable in component["algebraic"].as_array().into_iter().flatten() {
                    if let Some(id) = variable["id"].as_str() {
                        out.states.insert(id.to_string());
                    }
                }
            } else {
                out.states.extend(closed_form_states(model));
            }
        }
        // A spatial field (issue #22): its reaction reads the field's local value as the state
        // named by the field and the cell centre as the individual parameter its coordinate names.
        for field in model["spatial_fields"].as_array().into_iter().flatten() {
            if let Some(id) = field["id"].as_str() {
                out.states.insert(id.to_string());
            }
            if let Some(id) = field["domain"]["coordinate"].as_str() {
                out.individuals.insert(id.to_string());
            }
        }
        fn read_covariates(value: &Value, out: &mut BTreeSet<String>) {
            match value {
                Value::Object(map) => {
                    match map.get("op").and_then(Value::as_str) {
                        Some(
                            "covariate" | "has_covariate_occurred" | "categorical_covariate_equals",
                        ) => {
                            if let Some(id) = map.get("id").and_then(Value::as_str) {
                                out.insert(id.to_string());
                            }
                        }
                        Some("categorical_select" | "categorical_condition") => {
                            if let Some(id) = map.get("covariate").and_then(Value::as_str) {
                                out.insert(id.to_string());
                            }
                        }
                        _ => {}
                    }
                    // A time-to-event likelihood's follow-up end is a covariate it reads (#387).
                    if let Some(id) = map.get("end_of_follow_up").and_then(Value::as_str) {
                        out.insert(id.to_string());
                    }
                    map.values().for_each(|v| read_covariates(v, out));
                }
                Value::Array(items) => items.iter().for_each(|v| read_covariates(v, out)),
                _ => {}
            }
        }
        read_covariates(model, &mut out.covariates);
        out
    }

    /// The classes `name` is declared in.
    pub fn classes(&self, name: &str) -> Vec<LeafClass> {
        let mut out = Vec::new();
        if self.parameters.contains(name) {
            out.push(LeafClass::Parameter);
        }
        if self.random_effects.contains(name) {
            out.push(LeafClass::RandomEffect);
        }
        if self.individuals.contains(name) {
            out.push(LeafClass::Individual);
        }
        if self.covariates.contains(name) {
            out.push(LeafClass::Covariate);
        }
        if self.states.contains(name) {
            out.push(LeafClass::State);
        }
        out
    }

    /// The leaf a bare `name` means, or why it means none.
    pub fn resolve(&self, name: &str) -> Result<Value, String> {
        let classes = self.classes(name);
        match classes.as_slice() {
            [class] => Ok(json!({"op": class.op(), "id": name})),
            [] => Err(format!(
                "`{name}` is not declared as a population parameter, random effect, individual \
                 parameter, covariate or state; write `covariate({name})` to read it as data, or \
                 declare it first"
            )),
            many => {
                let words: Vec<String> = many.iter().map(|c| c.word().to_string()).collect();
                let forms: Vec<String> = many
                    .iter()
                    .map(|c| format!("`{}({name})`", c.op()))
                    .collect();
                Err(format!(
                    "`{name}` is declared as {}; write {}",
                    words.join(" and "),
                    forms.join(" or ")
                ))
            }
        }
    }
}

// ---- errors -------------------------------------------------------------------------------------

/// Why a text could not be read, with the column (1-based) it failed at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextError {
    pub column: usize,
    pub message: String,
}

impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "column {}: {}", self.column, self.message)
    }
}

impl std::error::Error for TextError {}

// ---- lexer --------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Number(String),
    Ident(String),
    Str(String),
    Punct(char),
    End,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    /// Byte offset of the token's first character.
    start: usize,
}

fn lex(text: &str) -> Result<Vec<Token>, TextError> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if c.is_ascii_digit() || (c == '.' && bytes.get(i + 1).is_some_and(|d| d.is_ascii_digit()))
        {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let word = &text[start..i];
            if serde_json::from_str::<serde_json::Number>(word).is_err() {
                return Err(TextError {
                    column: start + 1,
                    message: format!("`{word}` is not a number"),
                });
            }
            out.push(Token {
                tok: Tok::Number(word.to_string()),
                start,
            });
        } else if c.is_ascii_alphabetic() || c == '_' {
            // A composed model's ids are namespaced, `pk.CL`.
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            out.push(Token {
                tok: Tok::Ident(text[start..i].to_string()),
                start,
            });
        } else if c == '"' {
            i += 1;
            let mut s = String::new();
            loop {
                match bytes.get(i) {
                    None => {
                        return Err(TextError {
                            column: start + 1,
                            message: "unterminated string".into(),
                        })
                    }
                    Some(b'"') => {
                        i += 1;
                        break;
                    }
                    Some(b'\\') => {
                        let next = text[i + 1..].chars().next().ok_or(TextError {
                            column: i + 1,
                            message: "unterminated escape".into(),
                        })?;
                        s.push(next);
                        i += 1 + next.len_utf8();
                    }
                    Some(_) => {
                        let next = text[i..].chars().next().expect("a character starts here");
                        s.push(next);
                        i += next.len_utf8();
                    }
                }
            }
            out.push(Token {
                tok: Tok::Str(s),
                start,
            });
        } else if "()[],=+-*/^".contains(c) {
            out.push(Token {
                tok: Tok::Punct(c),
                start,
            });
            i += 1;
        } else {
            let c = text[start..].chars().next().unwrap_or(c);
            return Err(TextError {
                column: start + 1,
                message: format!("unexpected character `{c}`"),
            });
        }
    }
    out.push(Token {
        tok: Tok::End,
        start: bytes.len(),
    });
    Ok(out)
}

// ---- parser -------------------------------------------------------------------------------------

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    declarations: &'a Declarations,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos].tok
    }

    fn column(&self) -> usize {
        self.tokens[self.pos].start + 1
    }

    fn next(&mut self) -> Token {
        let token = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        token
    }

    fn is_punct(&self, c: char) -> bool {
        *self.peek() == Tok::Punct(c)
    }

    fn expect(&mut self, c: char) -> Result<(), TextError> {
        if self.is_punct(c) {
            self.next();
            Ok(())
        } else {
            Err(self.error(format!("expected `{c}`, found {}", self.describe())))
        }
    }

    fn describe(&self) -> String {
        match self.peek() {
            Tok::Number(n) => format!("`{n}`"),
            Tok::Ident(i) => format!("`{i}`"),
            Tok::Str(s) => format!("\"{s}\""),
            Tok::Punct(c) => format!("`{c}`"),
            Tok::End => "the end of the text".into(),
        }
    }

    fn error(&self, message: String) -> TextError {
        TextError {
            column: self.column(),
            message,
        }
    }

    fn sum(&mut self) -> Result<Value, TextError> {
        let mut acc = self.prod()?;
        loop {
            if self.is_punct('+') {
                let mut args = vec![acc];
                while self.is_punct('+') {
                    self.next();
                    args.push(self.prod()?);
                }
                acc = json!({"op": "add", "args": args});
            } else if self.is_punct('-') {
                self.next();
                let right = self.prod()?;
                acc = json!({"op": "subtract", "left": acc, "right": right});
            } else {
                return Ok(acc);
            }
        }
    }

    fn prod(&mut self) -> Result<Value, TextError> {
        let mut acc = self.unary()?;
        loop {
            if self.is_punct('*') {
                let mut args = vec![acc];
                while self.is_punct('*') {
                    self.next();
                    args.push(self.unary()?);
                }
                acc = json!({"op": "multiply", "args": args});
            } else if self.is_punct('/') {
                self.next();
                let right = self.unary()?;
                acc = json!({"op": "divide", "numerator": acc, "denominator": right});
            } else {
                return Ok(acc);
            }
        }
    }

    /// A `-` glued to a digit where an operand may start is a negative constant.
    fn negative_number(&self) -> Option<String> {
        if !self.is_punct('-') {
            return None;
        }
        let here = &self.tokens[self.pos];
        let next = self.tokens.get(self.pos + 1)?;
        match &next.tok {
            Tok::Number(n) if next.start == here.start + 1 => Some(format!("-{n}")),
            _ => None,
        }
    }

    fn unary(&mut self) -> Result<Value, TextError> {
        if let Some(number) = self.negative_number() {
            self.next();
            self.next();
            return Ok(json!({"op": "constant", "value": number_value(&number)}));
        }
        if self.is_punct('-') {
            self.next();
            let arg = self.unary()?;
            return Ok(json!({"op": "negate", "arg": arg}));
        }
        self.power()
    }

    fn power(&mut self) -> Result<Value, TextError> {
        let base = self.atom()?;
        if self.is_punct('^') {
            self.next();
            let exponent = self.unary()?;
            return Ok(json!({"op": "pow", "base": base, "exponent": exponent}));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Value, TextError> {
        match self.peek().clone() {
            Tok::Number(n) => {
                self.next();
                Ok(json!({"op": "constant", "value": number_value(&n)}))
            }
            Tok::Punct('(') => {
                self.next();
                let inner = self.sum()?;
                self.expect(')')?;
                Ok(inner)
            }
            Tok::Ident(name) => {
                let column = self.column();
                self.next();
                if self.is_punct('(') {
                    self.next();
                    if let Some(classes) = self.declarations.mixtures.get(&name) {
                        return self.by_class(&name, classes, column);
                    }
                    return self.call(&name, column);
                }
                if KEYWORDS.contains(&name.as_str()) {
                    return Ok(json!({"op": name}));
                }
                self.declarations
                    .resolve(&name)
                    .map_err(|message| TextError { column, message })
            }
            _ => Err(self.error(format!("expected an expression, found {}", self.describe()))),
        }
    }

    /// `EM = a, PM = b)` after `MIXTURE(`: each class's value, the last one standing for every class
    /// not named before it. It is the last class left, or `otherwise`.
    fn by_class(
        &mut self,
        mixture: &str,
        classes: &[String],
        column: usize,
    ) -> Result<Value, TextError> {
        let mut branches: Vec<(String, Value)> = Vec::new();
        loop {
            let at = self.column();
            let class = match self.peek().clone() {
                Tok::Ident(word) | Tok::Str(word) => word,
                _ => {
                    return Err(self.error(format!(
                        "expected `CLASS = value` for a class of `{mixture}`, found {}",
                        self.describe()
                    )))
                }
            };
            self.next();
            self.expect('=')?;
            let refuse = |message: String| TextError {
                column: at,
                message,
            };
            if branches.iter().any(|(c, _)| *c == class) {
                return Err(refuse(format!("`{class}` is given twice")));
            }
            if class != "otherwise" && !classes.contains(&class) {
                return Err(refuse(format!(
                    "`{class}` is no class of `{mixture}`; its classes are {}",
                    classes.join(", ")
                )));
            }
            branches.push((class, self.sum()?));
            if !self.is_punct(',') {
                break;
            }
            self.next();
        }
        self.expect(')')?;
        let (last, mut value) = branches.pop().expect("one branch was read");
        let named = |class: &String| branches.iter().any(|(c, _)| c == class);
        let missing: Vec<&str> = classes
            .iter()
            .filter(|c| **c != last && !named(c))
            .map(String::as_str)
            .collect();
        if branches.is_empty() || named(&"otherwise".to_string()) {
            return Err(TextError {
                column,
                message: format!(
                    "`{mixture}` needs a value for each class, `otherwise` last if at all"
                ),
            });
        }
        if last != "otherwise" && !missing.is_empty() {
            return Err(TextError {
                column,
                message: format!(
                    "`{mixture}` has no value for {}; add it, or end with `otherwise = ...`",
                    missing.join(", ")
                ),
            });
        }
        for (class, then) in branches.into_iter().rev() {
            value = json!({"op": "mixture_select", "mixture": mixture, "class": class,
                           "then": then, "otherwise": value});
        }
        Ok(value)
    }

    /// The arguments of `name(`, the `(` consumed.
    fn call(&mut self, name: &str, column: usize) -> Result<Value, TextError> {
        let node = if name == "pow" {
            node("pow").expect("pow is a node")
        } else {
            node(name).ok_or(TextError {
                column,
                message: format!("`{name}` is not an expression node"),
            })?
        };
        let mut object = Map::new();
        object.insert("op".into(), json!(node.op));
        let mut positional = 0usize;
        let mut keyed = false;
        if !self.is_punct(')') {
            loop {
                let field_column = self.column();
                let (field, value) = if let (Tok::Ident(key), true) = (
                    self.peek().clone(),
                    self.tokens
                        .get(self.pos + 1)
                        .is_some_and(|t| t.tok == Tok::Punct('=')),
                ) {
                    let key_column = self.column();
                    self.next();
                    self.next();
                    keyed = true;
                    let kind = node
                        .fields
                        .iter()
                        .find(|(f, _)| *f == key)
                        .map(|(_, k)| *k)
                        .ok_or_else(|| TextError {
                            column: key_column,
                            message: format!(
                                "`{}` has no field `{key}`; its fields are {}",
                                node.op,
                                field_list(node)
                            ),
                        })?;
                    (key, self.value(kind)?)
                } else {
                    if keyed {
                        return Err(
                            self.error("a positional argument cannot follow a keyed one".into())
                        );
                    }
                    let field = node.positional.get(positional).ok_or_else(|| {
                        self.error(format!(
                            "`{}` takes {} positional argument{}; its fields are {}",
                            node.op,
                            node.positional.len(),
                            if node.positional.len() == 1 { "" } else { "s" },
                            field_list(node)
                        ))
                    })?;
                    positional += 1;
                    let kind = node
                        .fields
                        .iter()
                        .find(|(f, _)| f == field)
                        .map(|(_, k)| *k)
                        .expect("a positional field is a field");
                    (field.to_string(), self.value(kind)?)
                };
                if object.contains_key(&field) {
                    return Err(TextError {
                        column: field_column,
                        message: format!("`{field}` is given twice"),
                    });
                }
                object.insert(field, value);
                if self.is_punct(',') {
                    self.next();
                    continue;
                }
                break;
            }
        }
        self.expect(')')?;
        Ok(Value::Object(object))
    }

    fn value(&mut self, kind: FieldKind) -> Result<Value, TextError> {
        match kind {
            FieldKind::Expression => self.sum(),
            FieldKind::Expressions => {
                self.expect('[')?;
                let mut items = Vec::new();
                if !self.is_punct(']') {
                    loop {
                        items.push(self.sum()?);
                        if self.is_punct(',') {
                            self.next();
                            continue;
                        }
                        break;
                    }
                }
                self.expect(']')?;
                Ok(Value::Array(items))
            }
            FieldKind::Scalar => self.scalar(),
            FieldKind::Lag => match self.scalar()? {
                Value::Number(n) => Ok(json!({ "source": "literal", "value": n })),
                Value::String(id) => Ok(json!({ "source": "fixed", "id": id })),
                _ => Err(self.error(
                    "expected a lag: a number such as 1.5 or a population parameter such as TAU"
                        .into(),
                )),
            },
            FieldKind::Unit => match self.scalar()? {
                Value::String(symbol) => Ok(json!({ "symbol": symbol })),
                Value::Number(n) => Ok(json!({ "symbol": n.to_string() })),
                _ => Err(self.error("expected a unit symbol, such as h or \"1/h\"".into())),
            },
            FieldKind::Select => match self.scalar()? {
                Value::Number(n) => Ok(json!({ "index": n })),
                word @ Value::String(_) => Ok(word),
                _ => Err(self.error(
                    "expected a selection: last, first, next, or an anchor's position such as 2"
                        .into(),
                )),
            },
            FieldKind::Smoothing => {
                match self.peek().clone() {
                    Tok::Ident(word) if word == "window" => self.next(),
                    _ => {
                        return Err(self.error(format!(
                            "expected a smoothing window such as window(width=2, unit=h), found {}",
                            self.describe()
                        )))
                    }
                };
                self.expect('(')?;
                let mut object = Map::new();
                loop {
                    let Tok::Ident(key) = self.peek().clone() else {
                        return Err(self.error(format!(
                            "a smoothing window's fields are keyed (`width=2`), found {}",
                            self.describe()
                        )));
                    };
                    self.next();
                    self.expect('=')?;
                    let value = match (key.as_str(), self.scalar()?) {
                        ("unit", Value::String(symbol)) => json!({ "symbol": symbol }),
                        ("unit", Value::Number(n)) => json!({ "symbol": n.to_string() }),
                        (_, value) => value,
                    };
                    object.insert(key, value);
                    if self.is_punct(',') {
                        self.next();
                        continue;
                    }
                    break;
                }
                self.expect(')')?;
                Ok(Value::Object(object))
            }
            FieldKind::Anchor => {
                let Tok::Ident(kind) = self.peek().clone() else {
                    return Err(self.error(format!(
                        "expected an anchor such as dose(basis=record), found {}",
                        self.describe()
                    )));
                };
                self.next();
                let mut object = Map::new();
                object.insert("kind".into(), Value::String(kind));
                if self.is_punct('(') {
                    self.next();
                    if !self.is_punct(')') {
                        loop {
                            let Tok::Ident(key) = self.peek().clone() else {
                                return Err(self.error(format!(
                                    "an anchor's fields are keyed (`basis=record`), found {}",
                                    self.describe()
                                )));
                            };
                            self.next();
                            self.expect('=')?;
                            let value = self.scalar()?;
                            object.insert(key, value);
                            if self.is_punct(',') {
                                self.next();
                                continue;
                            }
                            break;
                        }
                    }
                    self.expect(')')?;
                }
                Ok(Value::Object(object))
            }
        }
    }

    fn scalar(&mut self) -> Result<Value, TextError> {
        if let Some(number) = self.negative_number() {
            self.next();
            self.next();
            return Ok(number_value(&number));
        }
        match self.peek().clone() {
            Tok::Number(n) => {
                self.next();
                Ok(number_value(&n))
            }
            Tok::Ident(word) => {
                self.next();
                Ok(Value::String(word))
            }
            Tok::Str(s) => {
                self.next();
                Ok(Value::String(s))
            }
            Tok::Punct('[') => {
                self.next();
                let mut items = Vec::new();
                if !self.is_punct(']') {
                    loop {
                        items.push(self.scalar()?);
                        if self.is_punct(',') {
                            self.next();
                            continue;
                        }
                        break;
                    }
                }
                self.expect(']')?;
                Ok(Value::Array(items))
            }
            _ => Err(self.error(format!(
                "expected a number, a word, a string or a list, found {}",
                self.describe()
            ))),
        }
    }
}

fn field_list(node: &Node) -> String {
    if node.fields.is_empty() {
        return "none".into();
    }
    node.fields
        .iter()
        .map(|(f, _)| format!("`{f}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn number_value(text: &str) -> Value {
    serde_json::from_str::<serde_json::Number>(text)
        .map(Value::Number)
        .expect("the lexer accepted a number")
}

/// Reads `text` as an expression against `declarations`.
pub fn parse(text: &str, declarations: &Declarations) -> Result<Expression, TextError> {
    let value = parse_value(text, declarations)?;
    serde_json::from_value(value).map_err(|e| TextError {
        column: 1,
        message: format!("not an expression the grammar accepts: {e}"),
    })
}

/// Reads `text` as the JSON object of an expression, before the grammar types it.
pub fn parse_value(text: &str, declarations: &Declarations) -> Result<Value, TextError> {
    let tokens = lex(text)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        declarations,
    };
    if *parser.peek() == Tok::End {
        return Err(parser.error("an expression is empty".into()));
    }
    let value = parser.sum()?;
    if *parser.peek() != Tok::End {
        return Err(parser.error(format!("unexpected {}", parser.describe())));
    }
    Ok(value)
}

// ---- printer ------------------------------------------------------------------------------------

const PREC_SUM: u8 = 1;
const PREC_PROD: u8 = 2;
const PREC_UNARY: u8 = 3;
const PREC_POW: u8 = 4;
const PREC_ATOM: u8 = 5;

/// Writes `expression` in the text form, the inverse of [`parse`] under the same declarations.
pub fn print(expression: &Expression, declarations: &Declarations) -> String {
    let value = serde_json::to_value(expression).expect("an expression serializes");
    print_value(&value, declarations)
}

/// Writes an expression's JSON object in the text form.
pub fn print_value(value: &Value, declarations: &Declarations) -> String {
    let mut out = String::new();
    write(value, declarations, &mut out);
    out
}

fn op_of(value: &Value) -> &str {
    value.get("op").and_then(Value::as_str).unwrap_or("")
}

fn precedence(value: &Value) -> u8 {
    match op_of(value) {
        "add" | "subtract" if infix_arity_ok(value) => PREC_SUM,
        "multiply" | "divide" if infix_arity_ok(value) => PREC_PROD,
        "negate" => PREC_UNARY,
        "pow" => PREC_POW,
        "constant" if number_text(value).starts_with('-') => PREC_UNARY,
        _ => PREC_ATOM,
    }
}

fn infix_arity_ok(value: &Value) -> bool {
    match op_of(value) {
        "add" | "multiply" => value["args"].as_array().is_some_and(|a| a.len() >= 2),
        _ => true,
    }
}

fn number_text(value: &Value) -> String {
    match &value["value"] {
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn write(value: &Value, d: &Declarations, out: &mut String) {
    let op = op_of(value);
    match op {
        "constant" => out.push_str(&number_text(value)),
        "add" | "multiply" if infix_arity_ok(value) => {
            let symbol = if op == "add" { " + " } else { " * " };
            let prec = precedence(value);
            for (i, arg) in value["args"].as_array().unwrap().iter().enumerate() {
                if i > 0 {
                    out.push_str(symbol);
                }
                // A child at this level, the same operator included, is parenthesised: a nested
                // n-ary node stays nested, and `a + b - c` keeps its tree.
                write_child(arg, d, out, precedence(arg) <= prec);
            }
        }
        "subtract" | "divide" => {
            let prec = precedence(value);
            let (left, right, symbol) = if op == "subtract" {
                (&value["left"], &value["right"], " - ")
            } else {
                (&value["numerator"], &value["denominator"], " / ")
            };
            write_child(left, d, out, precedence(left) < prec);
            out.push_str(symbol);
            write_child(right, d, out, precedence(right) <= prec);
        }
        "negate" => {
            out.push('-');
            let arg = &value["arg"];
            let mut inner = String::new();
            write_child(arg, d, &mut inner, precedence(arg) < PREC_UNARY);
            // `-3.0` is a negative constant, so a negated constant is `-(3.0)`.
            if inner.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
                out.push('(');
                out.push_str(&inner);
                out.push(')');
            } else {
                out.push_str(&inner);
            }
        }
        "pow" => {
            let base = &value["base"];
            let exponent = &value["exponent"];
            write_child(base, d, out, precedence(base) < PREC_ATOM);
            out.push_str(" ^ ");
            write_child(exponent, d, out, precedence(exponent) < PREC_UNARY);
        }
        "fixed" | "random_effect" | "individual" | "covariate" | "state" => {
            let id = value["id"].as_str().unwrap_or("");
            match d.resolve(id) {
                Ok(leaf) if leaf == *value && is_word(id) && !KEYWORDS.contains(&id) => {
                    out.push_str(id)
                }
                _ => write_call(value, d, out),
            }
        }
        _ if KEYWORDS.contains(&op) && value.as_object().is_some_and(|m| m.len() == 1) => {
            out.push_str(op)
        }
        _ => write_call(value, d, out),
    }
}

fn write_child(value: &Value, d: &Declarations, out: &mut String, parenthesize: bool) {
    if parenthesize {
        out.push('(');
        write(value, d, out);
        out.push(')');
    } else {
        write(value, d, out);
    }
}

/// A choice by class over a mixture the declarations name, as [`Parser::by_class`] reads it.
fn write_by_class(value: &Value, d: &Declarations, out: &mut String) -> bool {
    let Some(mixture) = value["mixture"].as_str() else {
        return false;
    };
    let Some(classes) = d.mixtures.get(mixture).filter(|_| is_word(mixture)) else {
        return false;
    };
    let mut branches = Vec::new();
    let mut rest = value;
    while op_of(rest) == "mixture_select" && rest["mixture"] == mixture {
        let class = rest["class"].as_str().unwrap_or_default().to_string();
        if class == "otherwise" || !classes.contains(&class) || branches.contains(&class) {
            break;
        }
        out.push_str(if branches.is_empty() { mixture } else { ", " });
        if branches.is_empty() {
            out.push('(');
        }
        write_scalar(&json!(class), out);
        out.push_str(" = ");
        write(&rest["then"], d, out);
        branches.push(class);
        rest = &rest["otherwise"];
    }
    if branches.is_empty() {
        return false;
    }
    let left: Vec<&String> = classes.iter().filter(|c| !branches.contains(c)).collect();
    out.push_str(", ");
    match left.as_slice() {
        [last] => write_scalar(&json!(last), out),
        _ => out.push_str("otherwise"),
    }
    out.push_str(" = ");
    write(rest, d, out);
    out.push(')');
    true
}

fn write_call(value: &Value, d: &Declarations, out: &mut String) {
    let op = op_of(value);
    if op == "mixture_select" && write_by_class(value, d, out) {
        return;
    }
    let Some(node) = node(op) else {
        // Not a node of the grammar: the raw object, so nothing is lost and the parser refuses it.
        out.push_str(&value.to_string());
        return;
    };
    let map = value.as_object().unwrap();
    out.push_str(op);
    out.push('(');
    let mut written = 0;
    let mut positional_done = true;
    for field in node.positional {
        match map.get(*field) {
            Some(v) if !v.is_null() && positional_done => {
                if written > 0 {
                    out.push_str(", ");
                }
                write_field_value(field, node, v, d, out);
                written += 1;
            }
            _ => positional_done = false,
        }
    }
    let positional_written: Vec<&str> = node.positional[..written].to_vec();
    for (field, _) in node.fields {
        if positional_written.contains(field) {
            continue;
        }
        let Some(v) = map.get(*field) else { continue };
        if v.is_null() {
            continue;
        }
        if written > 0 {
            out.push_str(", ");
        }
        out.push_str(field);
        out.push('=');
        write_field_value(field, node, v, d, out);
        written += 1;
    }
    out.push(')');
}

fn write_field_value(field: &str, node: &Node, v: &Value, d: &Declarations, out: &mut String) {
    let kind = node
        .fields
        .iter()
        .find(|(f, _)| *f == field)
        .map(|(_, k)| *k)
        .unwrap_or(FieldKind::Scalar);
    match kind {
        FieldKind::Expression => write(v, d, out),
        FieldKind::Expressions => {
            out.push('[');
            for (i, item) in v.as_array().into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(item, d, out);
            }
            out.push(']');
        }
        FieldKind::Scalar => write_scalar(v, out),
        FieldKind::Lag => write_scalar(v.get("value").or_else(|| v.get("id")).unwrap_or(v), out),
        FieldKind::Unit => write_scalar(v.get("symbol").unwrap_or(v), out),
        FieldKind::Select => write_scalar(v.get("index").unwrap_or(v), out),
        FieldKind::Smoothing => {
            out.push_str("window(width=");
            write_scalar(v.get("width").unwrap_or(&Value::Null), out);
            out.push_str(", unit=");
            let unit = v.get("unit").unwrap_or(&Value::Null);
            write_scalar(unit.get("symbol").unwrap_or(unit), out);
            out.push(')');
        }
        FieldKind::Anchor => {
            let kind = v.get("kind").and_then(Value::as_str).unwrap_or_default();
            out.push_str(kind);
            let fields: Vec<(&String, &Value)> = v
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(key, _)| *key != "kind")
                .collect();
            if !fields.is_empty() {
                out.push('(');
                for (i, (key, value)) in fields.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(key);
                    out.push('=');
                    write_scalar(value, out);
                }
                out.push(')');
            }
        }
    }
}

fn is_word(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

fn write_scalar(v: &Value, out: &mut String) {
    match v {
        Value::String(s) if is_word(s) => out.push_str(s),
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                if c == '"' || c == '\\' {
                    out.push('\\');
                }
                out.push(c);
            }
            out.push('"');
        }
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_scalar(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn decls() -> Declarations {
        Declarations {
            parameters: ["CL", "V", "X"].iter().map(|s| s.to_string()).collect(),
            random_effects: ["ETA_CL"].iter().map(|s| s.to_string()).collect(),
            individuals: ["CL_i", "X"].iter().map(|s| s.to_string()).collect(),
            covariates: ["WT", "SEX"].iter().map(|s| s.to_string()).collect(),
            states: ["Central"].iter().map(|s| s.to_string()).collect(),
            mixtures: BTreeMap::new(),
        }
    }

    fn fixed(id: &str) -> Value {
        json!({"op": "fixed", "id": id})
    }

    /// A choice by class is written over the mixture's name only where a front end names it, and
    /// reads back to the nested `mixture_select` it stands for.
    #[test]
    fn a_choice_by_class_is_the_nested_node() {
        let mut d = decls();
        let two = json!({"op": "mixture_select", "mixture": "M", "class": "A",
                         "then": fixed("CL"), "otherwise": fixed("V")});
        assert!(print_value(&two, &d).starts_with("mixture_select("));
        d.mixtures.insert("M".into(), vec!["A".into(), "B".into()]);
        assert_eq!(print_value(&two, &d), "M(A = CL, B = V)");
        assert_eq!(parse_value("M(A = CL, otherwise = V)", &d).unwrap(), two);
        for wrong in [
            "M(A = CL)",
            "M(A = CL, C = V)",
            "M(A = CL, A = V)",
            "M(otherwise = V)",
        ] {
            assert!(parse_value(wrong, &d).is_err(), "{wrong}");
        }
        d.mixtures.get_mut("M").unwrap().push("C".into());
        assert!(parse_value("M(A = CL, B = V)", &d).is_err());
        let three = json!({"op": "mixture_select", "mixture": "M", "class": "B",
                           "then": fixed("CL"), "otherwise": two});
        let text = print_value(&three, &d);
        assert_eq!(text, "M(B = CL, A = CL, C = V)");
        assert_eq!(parse_value(&text, &d).unwrap(), three);
    }

    fn cov(id: &str) -> Value {
        json!({"op": "covariate", "id": id})
    }

    fn constant(v: f64) -> Value {
        json!({"op": "constant", "value": v})
    }

    /// `text` reads as `expected`, types as an expression, and prints back as `canonical`
    /// (`text` itself where `None`).
    fn reads(text: &str, expected: Value, canonical: Option<&str>) {
        let d = decls();
        let value = parse_value(text, &d).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(value, expected, "{text}");
        let typed: Expression = serde_json::from_value(value.clone()).unwrap();
        let printed = print(&typed, &d);
        assert_eq!(printed, canonical.unwrap_or(text), "printed form of {text}");
        assert_eq!(
            parse_value(&printed, &d).unwrap(),
            expected,
            "reparse of {printed}"
        );
    }

    #[test]
    fn a_declared_conversion_reads_its_units_as_strings() {
        // Issue #240: an annotated unit is not a word, so it is written quoted.
        reads(
            "WT * conversion_factor(\"mg{morphine}\", \"nmol{morphine}\")",
            json!({"op": "multiply", "args": [cov("WT"), {"op": "conversion_factor",
                   "from": {"symbol": "mg{morphine}"}, "to": {"symbol": "nmol{morphine}"}}]}),
            None,
        );
        reads(
            "conversion_factor(mg, ug)",
            json!({"op": "conversion_factor", "from": {"symbol": "mg"}, "to": {"symbol": "ug"}}),
            None,
        );
    }

    #[test]
    fn an_anchored_clock_is_written_with_its_anchor_as_a_call() {
        // Issue #303: the anchor is a call on its kind, the selection a word or a position.
        let h = json!({"symbol": "h"});
        reads(
            "time_since(dose(basis=record), select=last, side=after, unit=h)",
            json!({"op": "time_since", "anchor": {"kind": "dose", "basis": "record"},
                   "select": "last", "side": "after", "unit": h}),
            None,
        );
        reads(
            "time_until(reset(compartments=[Central]), select=2, side=before, unit=h)",
            json!({"op": "time_until", "anchor": {"kind": "reset", "compartments": ["Central"]},
                   "select": {"index": 2}, "side": "before", "unit": h}),
            None,
        );
        reads(
            "has_time_anchor(time_since(state_start, select=first, side=after, unit=h))",
            json!({"op": "has_time_anchor", "clock": {"op": "time_since",
                   "anchor": {"kind": "state_start"}, "select": "first", "side": "after",
                   "unit": h}}),
            None,
        );
        // Stage 4: a tag filter, the nominal time, a regimen's cycle and a phase.
        reads(
            "time_since(dose(basis=record, level=tablet, tag=formulation), select=last, \
side=after, unit=h)",
            json!({"op": "time_since", "anchor": {"kind": "dose", "basis": "record",
                   "tag": "formulation", "level": "tablet"},
                   "select": "last", "side": "after", "unit": h}),
            None,
        );
        reads(
            "nominal_time(h)",
            json!({"op": "nominal_time", "unit": h}),
            None,
        );
        reads(
            "regimen_cycle_time(MAINT, unit=h)",
            json!({"op": "regimen_cycle_time", "series": "MAINT", "unit": h}),
            None,
        );
        reads(
            "calendar(time_of_day, unit=h)",
            json!({"op": "calendar", "projection": "time_of_day", "unit": h}),
            None,
        );
        reads(
            "phase(time(h), period=24.0, origin=6.5, range=radians)",
            json!({"op": "phase", "clock": {"op": "time", "unit": h}, "period": 24.0,
                   "origin": 6.5, "range": "radians"}),
            None,
        );
        reads(
            "time_since(occasion_start, select=last, side=after, unit=h)",
            json!({"op": "time_since", "anchor": {"kind": "occasion_start"},
                   "select": "last", "side": "after", "unit": h}),
            None,
        );
    }

    #[test]
    fn the_node_table_is_the_schema_s() {
        let schema = schemars::schema_for!(Expression);
        let value = serde_json::to_value(&schema).unwrap();
        fn kind_of(property: &Value) -> FieldKind {
            let is_expr = |v: &Value| {
                v.get("$ref")
                    .and_then(Value::as_str)
                    .is_some_and(|r| r == "#" || r.ends_with("/Expression"))
            };
            if is_expr(property) {
                FieldKind::Expression
            } else if property
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|r| r.ends_with("/Unit"))
            {
                FieldKind::Unit
            } else if property
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|r| r.ends_with("/TimeAnchor"))
            {
                FieldKind::Anchor
            } else if property
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|r| r.ends_with("/AnchorSelect"))
            {
                FieldKind::Select
            } else if property
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|r| r.ends_with("/DelayLag"))
            {
                FieldKind::Lag
            } else if serde_json::to_string(property)
                .is_ok_and(|text| text.contains("/SwitchSmoothing\""))
            {
                FieldKind::Smoothing
            } else if property.get("type") == Some(&json!("array"))
                && property.get("items").is_some_and(is_expr)
            {
                FieldKind::Expressions
            } else {
                FieldKind::Scalar
            }
        }
        fn variants(value: &Value, out: &mut Vec<(String, Vec<(String, FieldKind)>)>) {
            match value {
                Value::Object(map) => {
                    if let Some(Value::Object(props)) = map.get("properties") {
                        if let Some(Value::String(op)) =
                            props.get("op").and_then(|o| o.get("const"))
                        {
                            let fields = props
                                .iter()
                                .filter(|(k, _)| *k != "op")
                                .map(|(k, v)| (k.clone(), kind_of(v)))
                                .collect();
                            out.push((op.clone(), fields));
                            return;
                        }
                    }
                    map.values().for_each(|v| variants(v, out));
                }
                Value::Array(items) => items.iter().for_each(|v| variants(v, out)),
                _ => {}
            }
        }
        let mut grammar = Vec::new();
        variants(&value, &mut grammar);
        assert!(grammar.len() > 60);
        let grammar: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<String, FieldKind>,
        > = grammar
            .into_iter()
            .map(|(op, fields)| (op, fields.into_iter().collect()))
            .collect();
        let table: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<String, FieldKind>,
        > = NODES
            .iter()
            .map(|n| {
                (
                    n.op.to_string(),
                    n.fields.iter().map(|(f, k)| (f.to_string(), *k)).collect(),
                )
            })
            .collect();
        assert_eq!(table, grammar, "the node table and the grammar differ");
        for node in NODES {
            for p in node.positional {
                assert!(
                    node.fields.iter().any(|(f, _)| f == p),
                    "{}: positional `{p}` is not a field",
                    node.op
                );
            }
        }
        for keyword in KEYWORDS {
            assert!(node(keyword).is_some_and(|n| n.fields.is_empty()));
        }
    }

    fn model_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                if path
                    .file_name()
                    .is_some_and(|n| n == "target" || n == ".git")
                {
                    continue;
                }
                model_files(&path, out);
            } else if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".model.json"))
            {
                out.push(path);
            }
        }
    }

    fn strip_nulls(value: &Value) -> Value {
        match value {
            Value::Object(map) => Value::Object(
                map.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), strip_nulls(v)))
                    .collect(),
            ),
            Value::Array(items) => Value::Array(items.iter().map(strip_nulls).collect()),
            other => other.clone(),
        }
    }

    fn expression_roots(value: &Value, out: &mut Vec<Value>) {
        match value {
            Value::Object(map) => {
                if map
                    .get("op")
                    .and_then(Value::as_str)
                    .is_some_and(|op| node(op).is_some())
                {
                    out.push(value.clone());
                    return;
                }
                map.values().for_each(|v| expression_roots(v, out));
            }
            Value::Array(items) => items.iter().for_each(|v| expression_roots(v, out)),
            _ => {}
        }
    }

    #[test]
    fn every_expression_in_every_fixture_round_trips_exactly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        model_files(&root.join("fixtures"), &mut files);
        model_files(&root.join("validation"), &mut files);
        files.sort();
        let mut loaded = 0;
        let mut roots = 0;
        for file in files {
            let bytes = std::fs::read(&file).unwrap();
            let Ok(package) = mantra_model::load_model_package(&bytes) else {
                continue;
            };
            loaded += 1;
            let model = serde_json::to_value(&package.package.scientific_model).unwrap();
            let d = Declarations::of_value(&model);
            let mut expressions = Vec::new();
            expression_roots(&model, &mut expressions);
            for expression in expressions {
                roots += 1;
                let text = print_value(&expression, &d);
                let back = parse_value(&text, &d)
                    .unwrap_or_else(|e| panic!("{}: `{text}`: {e}", file.display()));
                assert_eq!(
                    back,
                    strip_nulls(&expression),
                    "{}: `{text}`",
                    file.display()
                );
                let typed: Expression = serde_json::from_value(expression.clone()).unwrap();
                assert_eq!(
                    parse(&text, &d).unwrap(),
                    typed,
                    "{}: `{text}`",
                    file.display()
                );
            }
        }
        assert!(loaded >= 120, "only {loaded} fixtures loaded");
        assert!(roots >= 400, "only {roots} expressions seen");
    }

    /// Issue #85: every expression `add_covariate_term` writes prints and parses back exactly.
    #[test]
    fn every_covariate_term_round_trips_exactly() {
        use crate::{CovariateChart, CovariateTerm, EffectEntry, NewParameter, TransformOperation};
        let source = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/one_compartment_oral.model.json"),
        )
        .unwrap();
        let terms = [
            CovariateTerm::Linear {
                chart: CovariateChart::Logit {
                    lower: 0.0,
                    upper: 200.0,
                },
                reference: 70.0,
            },
            CovariateTerm::FractionalPolynomial {
                powers: vec![-0.5, 0.0, 0.0],
                reference: 70.0,
            },
            CovariateTerm::RestrictedCubicSpline {
                chart: CovariateChart::Log,
                knots: vec![3.9, 4.1, 4.3, 4.6],
                reference: 70.0,
            },
            CovariateTerm::TreatmentContrasts {
                levels: vec!["a".into(), "b".into(), "c".into()],
                reference_level: "a".into(),
            },
        ];
        for (index, term) in terms.into_iter().enumerate() {
            let coefficients = (0..term.coefficient_count())
                .map(|k| NewParameter {
                    id: format!("T{index}_{k}"),
                    value: 0.0,
                    unit: "1".into(),
                    domain: "real".into(),
                })
                .collect();
            let out = crate::apply_operations(
                &source,
                &[TransformOperation::AddCovariateTerm {
                    individual_parameter: "CL_i".into(),
                    covariate: "WT".into(),
                    term,
                    entry: EffectEntry::Multiplicative,
                    coefficients,
                }],
                crate::Gate::Load,
            )
            .unwrap();
            let package: Value = serde_json::from_slice(&out.bytes).unwrap();
            let model = &package["scientific_model"];
            let d = Declarations::of_value(model);
            let expression = &model["individual_parameters"][0]["expression"];
            let text = print_value(expression, &d);
            let back = parse_value(&text, &d).unwrap_or_else(|e| panic!("`{text}`: {e}"));
            assert_eq!(back, strip_nulls(expression), "`{text}`");
        }
    }

    #[test]
    fn numbers_print_as_serde_json_writes_them() {
        for x in [
            0.1,
            70.0,
            1e21,
            1e-7,
            2.5e-300,
            -0.0,
            4.0,
            0.75,
            f64::MAX,
            1.0 / 3.0,
        ] {
            let text = print_value(&constant(x), &decls());
            assert_eq!(text, serde_json::to_string(&x).unwrap(), "{x}");
            let back = parse_value(&text, &decls()).unwrap();
            assert_eq!(
                back["value"].as_f64().unwrap().to_bits(),
                x.to_bits(),
                "{text}"
            );
        }
    }

    #[test]
    fn arithmetic_keeps_its_tree() {
        reads(
            "2.0 - -3.0",
            json!({"op": "subtract", "left": constant(2.0), "right": constant(-3.0)}),
            None,
        );
        reads(
            "-CL ^ 2.0",
            json!({"op": "negate", "arg": {"op": "pow", "base": fixed("CL"), "exponent": constant(2.0)}}),
            None,
        );
        reads(
            "(-CL) ^ 2.0",
            json!({"op": "pow", "base": {"op": "negate", "arg": fixed("CL")}, "exponent": constant(2.0)}),
            None,
        );
        reads(
            "(-3.0) ^ 2.0",
            json!({"op": "pow", "base": constant(-3.0), "exponent": constant(2.0)}),
            None,
        );
        reads(
            "-(3.0)",
            json!({"op": "negate", "arg": constant(3.0)}),
            None,
        );
        reads(
            "CL - (V - WT)",
            json!({"op": "subtract", "left": fixed("CL"), "right": {"op": "subtract", "left": fixed("V"), "right": cov("WT")}}),
            None,
        );
        reads(
            "CL - V - WT",
            json!({"op": "subtract", "left": {"op": "subtract", "left": fixed("CL"), "right": fixed("V")}, "right": cov("WT")}),
            None,
        );
        reads(
            "CL + V + WT",
            json!({"op": "add", "args": [fixed("CL"), fixed("V"), cov("WT")]}),
            None,
        );
        reads(
            "(CL + V) + WT",
            json!({"op": "add", "args": [{"op": "add", "args": [fixed("CL"), fixed("V")]}, cov("WT")]}),
            None,
        );
        reads(
            "CL + V - WT",
            json!({"op": "subtract", "left": {"op": "add", "args": [fixed("CL"), fixed("V")]}, "right": cov("WT")}),
            None,
        );
        reads(
            "(CL - V) + WT",
            json!({"op": "add", "args": [{"op": "subtract", "left": fixed("CL"), "right": fixed("V")}, cov("WT")]}),
            None,
        );
        reads(
            "CL * -V",
            json!({"op": "multiply", "args": [fixed("CL"), {"op": "negate", "arg": fixed("V")}]}),
            None,
        );
        reads(
            "CL * V / WT",
            json!({"op": "divide", "numerator": {"op": "multiply", "args": [fixed("CL"), fixed("V")]}, "denominator": cov("WT")}),
            None,
        );
        reads(
            "CL / (V * WT)",
            json!({"op": "divide", "numerator": fixed("CL"), "denominator": {"op": "multiply", "args": [fixed("V"), cov("WT")]}}),
            None,
        );
        reads(
            "CL ^ V ^ 2.0",
            json!({"op": "pow", "base": fixed("CL"), "exponent": {"op": "pow", "base": fixed("V"), "exponent": constant(2.0)}}),
            None,
        );
        reads(
            "(CL ^ V) ^ 2.0",
            json!({"op": "pow", "base": {"op": "pow", "base": fixed("CL"), "exponent": fixed("V")}, "exponent": constant(2.0)}),
            None,
        );
        reads(
            "pow(CL, 2.0)",
            json!({"op": "pow", "base": fixed("CL"), "exponent": constant(2.0)}),
            Some("CL ^ 2.0"),
        );
        reads(
            "CL * (WT / 70.0) ^ 0.75 * exp(ETA_CL)",
            json!({"op": "multiply", "args": [
                fixed("CL"),
                {"op": "pow", "base": {"op": "divide", "numerator": cov("WT"), "denominator": constant(70.0)}, "exponent": constant(0.75)},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
            ]}),
            None,
        );
        reads(
            "--CL",
            json!({"op": "negate", "arg": {"op": "negate", "arg": fixed("CL")}}),
            None,
        );
        reads("prediction", json!({"op": "prediction"}), None);
        reads(
            "add(args=[CL])",
            json!({"op": "add", "args": [fixed("CL")]}),
            None,
        );
        reads(
            "individual(CL_i) * state(Central)",
            json!({"op": "multiply", "args": [{"op": "individual", "id": "CL_i"}, {"op": "state", "id": "Central"}]}),
            Some("CL_i * Central"),
        );
    }

    #[test]
    fn the_call_form_names_the_grammar_s_fields() {
        reads(
            "min(CL, V)",
            json!({"op": "min", "left": fixed("CL"), "right": fixed("V")}),
            None,
        );
        reads(
            "condition(WT, less_than=70.0, then=1.0, otherwise=0.0)",
            json!({"op": "condition", "test_value": cov("WT"), "less_than": 70.0, "then": constant(1.0), "otherwise": constant(0.0)}),
            None,
        );
        reads(
            "select(cmp=gt, lhs=observation, rhs=lloq, then=1.0, otherwise=0.0)",
            json!({"op": "select", "cmp": "gt", "lhs": {"op": "observation"}, "rhs": {"op": "lloq"}, "then": constant(1.0), "otherwise": constant(0.0)}),
            None,
        );
        // Issue #303, Stage 5: a smoothing window, held as a width and its unit.
        reads(
            "select(cmp=ge, lhs=time(h), rhs=2.0, then=1.0, otherwise=0.0, smoothing=window(width=0.5, unit=h))",
            json!({"op": "select", "cmp": "ge", "lhs": {"op": "time", "unit": {"symbol": "h"}},
                   "rhs": constant(2.0), "then": constant(1.0),
                   "otherwise": constant(0.0),
                   "smoothing": {"width": 0.5, "unit": {"symbol": "h"}}}),
            None,
        );
        reads(
            "omega(IIV, ETA_CL, ETA_CL, form=variance)",
            json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
            None,
        );
        reads(
            "CL * network(EFF, [V, (V - 20.0) / 5.0], EFFECT)",
            json!({"op": "multiply", "args": [fixed("CL"), {"op": "network", "network": "EFF",
                   "inputs": [fixed("V"), {"op": "divide", "numerator": {"op": "subtract",
                   "left": fixed("V"), "right": constant(20.0)}, "denominator": constant(5.0)}],
                   "output": "EFFECT"}]}),
            None,
        );
        reads(
            "summary(mean)",
            json!({"op": "summary", "id": "mean"}),
            None,
        );
        reads(
            "linear_algebra(function=solve, n=2, matrix=[CL, V, V, CL], vector=[1.0, 2.0], index=0)",
            json!({"op": "linear_algebra", "function": "solve", "n": 2, "matrix": [fixed("CL"), fixed("V"), fixed("V"), fixed("CL")], "vector": [constant(1.0), constant(2.0)], "index": 0}),
            None,
        );
        reads(
            "categorical_select(covariate=SEX, cmp=eq, value=\"M 1\", then=1.0, otherwise=0.0)",
            json!({"op": "categorical_select", "covariate": "SEX", "cmp": "eq", "value": "M 1", "then": constant(1.0), "otherwise": constant(0.0)}),
            None,
        );
        reads(
            "sigma(SIGMA_ADD, form=variance)",
            json!({"op": "sigma", "id": "SIGMA_ADD", "form": "variance"}),
            None,
        );
        reads(
            "logsumexp(args=[CL, V])",
            json!({"op": "logsumexp", "args": [fixed("CL"), fixed("V")]}),
            None,
        );
    }

    #[test]
    fn a_name_is_resolved_by_the_model_or_refused_naming_the_classes() {
        let d = decls();
        let undeclared = parse_value("Q * 2.0", &d).unwrap_err();
        assert_eq!(undeclared.column, 1);
        assert!(
            undeclared.message.contains("`Q` is not declared")
                && undeclared.message.contains("covariate(Q)"),
            "{undeclared}"
        );
        let ambiguous = parse_value("CL * X", &d).unwrap_err();
        assert_eq!(ambiguous.column, 6);
        assert!(
            ambiguous
                .message
                .contains("a population parameter and an individual parameter")
                && ambiguous.message.contains("`fixed(X)` or `individual(X)`"),
            "{ambiguous}"
        );
        assert_eq!(parse_value("fixed(X)", &d).unwrap(), fixed("X"));
        assert_eq!(
            parse_value("individual(X)", &d).unwrap(),
            json!({"op": "individual", "id": "X"})
        );
        // An ambiguous leaf prints in its explicit form.
        assert_eq!(print_value(&fixed("X"), &d), "fixed(X)");
        assert_eq!(print_value(&fixed("Q"), &d), "fixed(Q)");
        // A keyword shadows a declaration.
        let mut shadow = decls();
        shadow.parameters.insert("dt".into());
        assert_eq!(parse_value("dt", &shadow).unwrap(), json!({"op": "dt"}));
        assert_eq!(parse_value("fixed(dt)", &shadow).unwrap(), fixed("dt"));
        assert_eq!(print_value(&fixed("dt"), &shadow), "fixed(dt)");
    }

    #[test]
    fn an_unknown_field_is_refused_at_its_column_with_the_node_s_fields() {
        let d = decls();
        let err =
            parse_value("condition(WT, lessthan=70.0, then=1.0, otherwise=0.0)", &d).unwrap_err();
        assert_eq!(err.column, 15);
        assert!(
            err.message.contains("`condition` has no field `lessthan`")
                && err.message.contains("`less_than`"),
            "{err}"
        );
        // The grammar refuses the key too, through the flattened threshold; were that to change,
        // the parser's own check would be what refuses it.
        let through_serde: Result<Expression, _> = serde_json::from_value(
            json!({"op": "condition", "test_value": cov("WT"), "lessthan": 70.0, "less_than": 70.0, "then": constant(1.0), "otherwise": constant(0.0)}),
        );
        assert!(through_serde.unwrap_err().to_string().contains("lessthan"));
    }

    #[test]
    fn a_malformed_text_names_its_column() {
        let d = decls();
        let cases = [
            (
                "CL +",
                5,
                "expected an expression, found the end of the text",
            ),
            ("(CL", 4, "expected `)`"),
            ("CL)", 3, "unexpected `)`"),
            ("", 1, "an expression is empty"),
            ("CL $ V", 4, "unexpected character `$`"),
            ("foo(CL)", 1, "`foo` is not an expression node"),
            ("exp(CL, V)", 9, "`exp` takes 1 positional argument"),
            (
                "exp(arg=CL, CL)",
                13,
                "a positional argument cannot follow a keyed one",
            ),
            ("exp(arg=CL, arg=V)", 13, "`arg` is given twice"),
            ("\"abc", 1, "unterminated string"),
        ];
        for (text, column, message) in cases {
            let err = parse_value(text, &d).unwrap_err();
            assert_eq!(err.column, column, "{text}: {err}");
            assert!(err.message.contains(message), "{text}: {err}");
        }
    }

    #[test]
    fn declarations_read_every_position_a_covariate_is_declared_or_read_in() {
        let model = json!({
            "parameters": [{"id": "CL"}],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"]},
                {"id": "G", "effects": ["G1"], "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "categorical_select", "covariate": "SEX", "cmp": "eq", "value": "M", "then": {"op": "constant", "value": 1.0}, "otherwise": {"op": "covariate", "id": "WT"}}
                ]}}
            ],
            "covariates": [{"id": "CRCL"}],
            "interface": {"inputs": [{"covariate": "DOSE_IN"}]},
            "components": [{"kind": "generic_ode", "compartments": ["Gut", "Central"]}],
            "endpoints": []
        });
        let d = Declarations::of_value(&model);
        assert_eq!(d.parameters, ["CL"].iter().map(|s| s.to_string()).collect());
        assert_eq!(
            d.random_effects,
            ["ETA_CL", "G1"].iter().map(|s| s.to_string()).collect()
        );
        assert_eq!(
            d.individuals,
            ["CL_i"].iter().map(|s| s.to_string()).collect()
        );
        assert_eq!(
            d.covariates,
            ["CRCL", "DOSE_IN", "SEX", "SITE", "WT"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(
            d.states,
            ["Central", "Gut"].iter().map(|s| s.to_string()).collect()
        );
    }
}
