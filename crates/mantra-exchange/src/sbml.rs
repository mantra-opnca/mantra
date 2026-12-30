//! SBML import (issue #329, slice 3): an SBML Level 3 Version 1 or 2 Core document, or a Level 2
//! Version 4 one by its declared version, read into one `generic_ode` component with its reactions
//! declared (`docs/exchange.md`).
//!
//! **What maps.** A species not fixed by a rule is a state held in **amount**; where SBML math reads
//! it as a concentration (`hasOnlySubstanceUnits="false"`) it reads `amount / size` of its
//! compartment, whatever the size is by then. A reaction's kinetic law is its rate in amount per time, so each SBML reaction is a
//! declared reaction (`basis` amount, `rate` its expression) over its non-boundary species, and the
//! derivatives are written as `N v` from them (the compiler proves them). A rate rule on a species
//! or parameter is a one-state reaction of stoichiometry one whose rate is the rule (times the
//! compartment size for a concentration). A conversion factor and a stoichiometry set by an
//! assignment or `stoichiometryMath` multiply the rate (#479). A parameter, compartment or
//! stoichiometry that a rate rule or an event changes is a state, and an event is a model event rule
//! triggered by a condition (#479, `sbml_events.rs`). Constant parameters and compartment sizes are fixed
//! parameters; a kinetic law's local parameters are fixed parameters named `<reaction>_<id>`; an
//! initial assignment of a constant is an individual parameter; assignment rules are inlined where
//! they are read (an algebraic loop is refused); function definitions are inlined; initial
//! amounts and concentrations and initial assignments give the initial state.
//!
//! **Algebraic rules** (issue #22) are constraints `0 = g` of the component: each non-constant
//! species or parameter that no reaction or other rule sets and an algebraic rule reads is an
//! algebraic variable, one per rule; a model whose rules do not determine exactly as many
//! symbols, or whose system is not of index one, is refused by name.
//!
//! **What is refused by name.** Delays, events beside an algebraic rule, a fast reaction, the size of
//! a compartment that declares none, a piecewise whose condition reads a state, a required package,
//! and every element the subset does not name.
//!
//! **What is lossy.** Annotations and notes, a package not marked required, constraints, and units
//! UCUM cannot express (declared `1`): each is an entry the caller accepts with `--allow-lossy`.
//!
//! **What the import declares.** SBML has no observation model and no dosing, so every observed
//! symbol named in the request becomes an output and an endpoint with an additive normal error
//! whose SD (`SD_<id>`, 1) the caller sets, and doses enter the requested (or first) state. These
//! are listed in [`SbmlImport::declared`], never in the certificate as a translation.

use std::collections::{BTreeMap, BTreeSet};

use mantra_interop::{TranslationCertificate, TranslationClass, TranslationEntry};
use roxmltree::{Document, Node};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::mathml::{Lambda, Resolve, Translator};

/// The adapter name a certificate carries.
pub const SBML_ADAPTER: &str = "mantra.sbml-import";

/// What the caller declares that SBML does not hold.
#[derive(Debug, Clone, Default)]
pub struct SbmlImportRequest {
    /// The symbols (species, parameters, compartments or assignment-rule variables) observed, each
    /// read as SBML math reads it, or a species read as `amount(ID)` or `concentration(ID)`; at
    /// least one.
    pub observe: Vec<String>,
    /// The time unit (UCUM) of SBML's time where the model's own `timeUnits` does not map.
    pub time_unit: Option<String>,
    /// The state doses enter; the first state where absent.
    pub dose_compartment: Option<String>,
    /// Whether lossy entries are accepted.
    pub allow_lossy: bool,
    /// Constant parameters read as covariates the caller's data sets (a PEtab condition's
    /// targets): each read through `covariate`, never a parameter of the package, and legal in a
    /// piecewise condition beside time, since its value is data.
    pub covariates: BTreeSet<String>,
    /// Symbols whose expressions the caller reads beside the package, as its dynamics read them.
    pub translate: BTreeSet<String>,
}

/// An import: the package, its certificate and what the import declared.
#[derive(Debug, Clone)]
pub struct SbmlImport {
    pub package: Value,
    /// Whether an initial value read the time: it holds only for a simulation that starts at 0.
    pub reads_initial_time: bool,
    pub certificate: TranslationCertificate,
    /// `(level, version)` of the document read.
    pub level_version: (u32, u32),
    /// What the import added that SBML does not hold (endpoints, residual SDs, dosing).
    pub declared: Vec<String>,
    /// The UCUM unit SBML's time is read in, where the model or the request gives one.
    pub time_unit: Option<String>,
    /// The unit each parameter read as a covariate declares (`1` where it declares none).
    pub covariate_units: BTreeMap<String, String>,
    /// The expression of each symbol of the request's `translate`.
    pub translated: BTreeMap<String, Value>,
}

const WITHOUT_MATH: &str = "has no math, so it says nothing (Level 3 Version 2 allows one)";

const CORE_NAMESPACES: [&str; 5] = [
    "http://www.sbml.org/sbml/level3/version1/core",
    "http://www.sbml.org/sbml/level3/version2/core",
    "http://www.sbml.org/sbml/level2/version3",
    "http://www.sbml.org/sbml/level2/version4",
    "http://www.sbml.org/sbml/level2/version5",
];

pub(crate) fn elements<'a, 'input>(
    node: Node<'a, 'input>,
) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|n| n.is_element())
}

pub(crate) fn child<'a, 'input>(node: Node<'a, 'input>, wanted: &str) -> Option<Node<'a, 'input>> {
    elements(node).find(|n| n.tag_name().name() == wanted)
}

pub(crate) fn list<'a, 'input>(
    node: Node<'a, 'input>,
    list: &str,
    item: &str,
) -> Vec<Node<'a, 'input>> {
    child(node, list)
        .map(|l| {
            elements(l)
                .filter(|n| n.tag_name().name() == item)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn boolean(
    node: Node<'_, '_>,
    attribute: &str,
    default: Option<bool>,
) -> Result<bool, String> {
    match node.attribute(attribute) {
        Some("true") | Some("1") => Ok(true),
        Some("false") | Some("0") => Ok(false),
        Some(other) => Err(format!(
            "{} `{}`: attribute {attribute}=\"{other}\" is not a boolean",
            node.tag_name().name(),
            node.attribute("id").unwrap_or("")
        )),
        None => default.ok_or_else(|| {
            format!(
                "{} `{}` does not declare `{attribute}`, which this level requires",
                node.tag_name().name(),
                node.attribute("id").unwrap_or("")
            )
        }),
    }
}

fn number(node: Node<'_, '_>, attribute: &str) -> Result<Option<f64>, String> {
    match node.attribute(attribute) {
        None => Ok(None),
        Some(text) => {
            let value: f64 = text.trim().parse().map_err(|_| {
                format!(
                    "{} `{}`: {attribute}=\"{text}\" is not a number",
                    node.tag_name().name(),
                    node.attribute("id").unwrap_or("")
                )
            })?;
            if value.is_finite() {
                Ok(Some(value))
            } else {
                Err(format!(
                    "{} `{}`: {attribute} is not finite",
                    node.tag_name().name(),
                    node.attribute("id").unwrap_or("")
                ))
            }
        }
    }
}

fn id_of(node: Node<'_, '_>) -> Result<String, String> {
    node.attribute("id")
        .map(str::to_string)
        .ok_or_else(|| format!("a <{}> without an id", node.tag_name().name()))
}

/// A UCUM symbol for an SBML unit kind with its exponent, scale and multiplier, where one exists.
fn ucum_unit(kind: &str, exponent: f64, scale: i64, multiplier: f64) -> Option<String> {
    let (base, prefixable) = match kind {
        "second" => ("s", true),
        "litre" | "liter" => ("L", true),
        "mole" => ("mol", true),
        "gram" => ("g", true),
        "metre" | "meter" => ("m", true),
        "kilogram" => ("kg", false),
        "dimensionless" | "item" => return (exponent != 0.0).then(|| "1".to_string()),
        _ => return None,
    };
    let base = if kind == "second" && scale == 0 {
        let named = [(1.0, "s"), (60.0, "min"), (3600.0, "h"), (86400.0, "d")];
        named
            .iter()
            .find(|(factor, _)| *factor == multiplier)
            .map(|(_, symbol)| symbol.to_string())?
    } else {
        if multiplier != 1.0 {
            return None;
        }
        let prefix = match scale {
            0 => "",
            3 => "k",
            -1 => "d",
            -2 => "c",
            -3 => "m",
            -6 => "u",
            -9 => "n",
            -12 => "p",
            -15 => "f",
            _ => return None,
        };
        if !prefixable && !prefix.is_empty() {
            return None;
        }
        format!("{prefix}{base}")
    };
    if exponent.fract() != 0.0 {
        return None;
    }
    let e = exponent as i64;
    Some(if e == 1 { base } else { format!("{base}{e}") })
}

fn checked_unit(symbol: String) -> Option<String> {
    mantra_types::Unit::new(symbol.clone()).ok().map(|_| symbol)
}

/// How a symbol of the model is read.
#[derive(Debug, Clone)]
pub(crate) enum Symbol {
    /// A fixed parameter holding the value read.
    Fixed(String),
    /// A parameter the request reads as a covariate.
    Covariate(String),
    /// An individual parameter holding the value read (an initial assignment of a constant).
    Individual(String),
    /// A state in amount; read as `amount / size` where `per_size` names the compartment. Where
    /// `from` is given the state holds the value less this one, its initial value: a state starts at
    /// no negative number, and a parameter an event changes may.
    State {
        state: String,
        per_size: Option<String>,
        from: Option<Value>,
    },
    /// A reaction's id: its rate, inlined.
    Rate,
    /// A species reference's id: its constant stoichiometry.
    Stoichiometry(f64),
    /// A symbol SBML gives a value the import does not read, or none (a compartment without a
    /// size): reading it is refused by name.
    Unread(String),
    /// An assignment rule's variable: its rule, inlined.
    Assigned,
}

impl Stoichiometry {
    fn of(value: Value) -> Self {
        match (value["op"].as_str(), value["value"].as_f64()) {
            (Some("constant"), Some(n)) => Self::Number(n),
            _ => Self::Expression(value),
        }
    }
}

pub(crate) struct Species {
    pub(crate) compartment: String,
    initial_amount: Option<f64>,
    initial_concentration: Option<f64>,
    /// The fixed parameter holding the initial concentration, in substance per size.
    concentration_parameter: Option<String>,
    /// The UCUM unit of the species' substance (`1` where it has none).
    substance_unit: String,
    pub(crate) only_substance: bool,
    boundary: bool,
    constant: bool,
    /// The constant parameter that converts reaction extent to this species' substance: its own,
    /// or the model's.
    conversion_factor: Option<String>,
}

/// How much of a species one unit of a reaction's extent makes.
enum Stoichiometry {
    Number(f64),
    /// Set by an assignment or `stoichiometryMath`: read into the rate.
    Expression(Value),
}

/// One species reference of a reaction: `sign` of its stoichiometry times the reaction's rate is
/// what it adds to the species.
struct Change<'a, 'input> {
    reaction: String,
    sign: f64,
    reference: Node<'a, 'input>,
}

/// The document's symbols and how each is read.
pub(crate) struct Model<'a, 'input> {
    pub(crate) symbols: BTreeMap<String, Symbol>,
    level3: bool,
    rate_rules: BTreeMap<String, Node<'a, 'input>>,
    /// Each reaction's kinetic law and its local parameters.
    kinetic_laws: BTreeMap<String, (Node<'a, 'input>, BTreeMap<String, Value>)>,
    /// What the reactions change, by species.
    changes: BTreeMap<String, Vec<Change<'a, 'input>>>,
    assignment_rules: BTreeMap<String, Node<'a, 'input>>,
    initial_assignments: BTreeMap<String, Node<'a, 'input>>,
    pub(crate) species: BTreeMap<String, Species>,
    /// The initial value of each parameter, and of each other symbol held as a state, by id.
    parameter_values: BTreeMap<String, Option<f64>>,
    /// The unit of each parameter, by id.
    parameter_units: BTreeMap<String, String>,
    pub(crate) time_unit: Option<String>,
}

/// The resolution of names in one context: dynamics, or the initial instant (where a state reads
/// its initial value).
pub(crate) struct Context<'m, 'f, 'a, 'input> {
    model: &'m Model<'a, 'input>,
    translator: &'m Translator<'f, 'a, 'input>,
    initial: bool,
    locals: Option<&'m BTreeMap<String, Value>>,
    /// Assignment rules and rates being inlined: a repeat is an algebraic loop.
    stack: std::cell::RefCell<Vec<String>>,
}

pub(crate) fn number_of(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn product(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn quotient(a: Value, b: Value) -> Value {
    json!({"op": "divide", "numerator": a, "denominator": b})
}

/// Multiplies each read of the time by the individual parameter `number`, one per unit of time, and
/// says whether there was one. A comparison of the time with numbers alone needs none: a literal
/// takes the unit it is compared in.
fn time_as_number(value: &mut Value, number: &str) -> bool {
    fn plain(value: &Value) -> bool {
        match value {
            Value::Object(map) => {
                !matches!(
                    map.get("op").and_then(Value::as_str),
                    Some("fixed" | "individual" | "covariate" | "state" | "random_effect")
                ) && map.values().all(plain)
            }
            Value::Array(items) => items.iter().all(plain),
            _ => true,
        }
    }
    match value {
        Value::Object(map) if map.get("op").and_then(Value::as_str) == Some("time") => {
            let time = Value::Object(std::mem::take(map));
            *value = product(time, json!({"op": "individual", "id": number}));
            true
        }
        Value::Object(map) => {
            let numbers = map.contains_key("cmp")
                && ["lhs", "rhs"]
                    .iter()
                    .all(|side| map.get(*side).is_none_or(plain));
            let mut read = false;
            for (key, inner) in map.iter_mut() {
                if !(numbers && matches!(key.as_str(), "lhs" | "rhs")) {
                    read |= time_as_number(inner, number);
                }
            }
            read
        }
        Value::Array(items) => {
            let mut read = false;
            for inner in items {
                read |= time_as_number(inner, number);
            }
            read
        }
        _ => false,
    }
}

/// Whether an expression moves along the solve: it reads a state or the time.
pub(crate) fn moves(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            matches!(
                map.get("op").and_then(Value::as_str),
                Some("state" | "time")
            ) || map.values().any(moves)
        }
        Value::Array(items) => items.iter().any(moves),
        _ => false,
    }
}

impl<'m, 'f, 'a, 'input> Context<'m, 'f, 'a, 'input> {
    /// Names as the dynamics read them.
    pub(crate) fn dynamics(
        model: &'m Model<'a, 'input>,
        translator: &'m Translator<'f, 'a, 'input>,
    ) -> Self {
        Self {
            model,
            translator,
            initial: false,
            locals: None,
            stack: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// `math`, standing for `id`, read where `id` is.
    fn inlined(
        &self,
        id: &str,
        math: Node<'a, 'input>,
        locals: Option<&BTreeMap<String, Value>>,
    ) -> Result<Value, String> {
        if self.stack.borrow().iter().any(|s| s == id) {
            return Err(format!(
                "the assignment rules through `{id}` form an algebraic loop ({} -> {id})",
                self.stack.borrow().join(" -> ")
            ));
        }
        self.stack.borrow_mut().push(id.to_string());
        let inner = Context {
            model: self.model,
            translator: self.translator,
            initial: self.initial,
            locals,
            stack: std::cell::RefCell::new(self.stack.borrow().clone()),
        };
        let value = self.translator.math(math, &inner);
        self.stack.borrow_mut().pop();
        value
    }

    /// How much of its species one unit of a reaction's extent makes at `reference`.
    fn stoichiometry(&self, reference: Node<'a, 'input>) -> Result<Stoichiometry, String> {
        if let Some(wrapper) = child(reference, "stoichiometryMath") {
            let math = child(wrapper, "math").ok_or("no math")?;
            let inner = Context::dynamics(self.model, self.translator);
            let inner = Context {
                initial: self.initial,
                ..inner
            };
            return Ok(Stoichiometry::of(self.translator.math(math, &inner)?));
        }
        let id = reference
            .attribute("id")
            .filter(|id| self.model.symbols.contains_key(*id));
        if let Some(id) = id {
            return Ok(Stoichiometry::of(self.symbol(id)?));
        }
        number(reference, "stoichiometry")?
            .or((!self.model.level3).then_some(1.0))
            .map(Stoichiometry::Number)
            .ok_or_else(|| "not declared".into())
    }

    /// The rate a compartment's size changes at along the solve, where it does.
    fn size_rate(&self, compartment: &str) -> Result<Option<Value>, String> {
        let rate = self.rate_of(compartment)?;
        Ok((rate["value"] != json!(0.0)).then_some(rate))
    }
}

impl Resolve for Context<'_, '_, '_, '_> {
    fn symbol(&self, id: &str) -> Result<Value, String> {
        if let Some(local) = self.locals.and_then(|l| l.get(id)) {
            return Ok(local.clone());
        }
        let symbol = self
            .model
            .symbols
            .get(id)
            .ok_or_else(|| format!("math reads `{id}`, which the model does not declare"))?;
        match symbol {
            Symbol::Fixed(p) => Ok(json!({"op": "fixed", "id": p})),
            Symbol::Covariate(p) => Ok(json!({"op": "covariate", "id": p})),
            Symbol::Individual(p) => Ok(json!({"op": "individual", "id": p})),
            Symbol::Stoichiometry(n) => Ok(json!({"op": "constant", "value": n})),
            Symbol::Unread(what) => Err(format!("math reads {what}, which is not read")),
            Symbol::Rate => match self.model.kinetic_laws.get(id) {
                Some((math, locals)) => self.inlined(id, *math, Some(locals)),
                None => Err(format!(
                    "math reads the rate of reaction `{id}`, which has no law"
                )),
            },
            Symbol::State {
                state,
                per_size,
                from,
            } => {
                let held = if self.initial {
                    self.model.initial_amount(state, self)?
                } else {
                    let held = json!({"op": "state", "id": state});
                    match from {
                        None => held,
                        Some(from) => json!({"op": "add", "args": [held, from]}),
                    }
                };
                Ok(match per_size {
                    None => held,
                    Some(c) => quotient(held, self.symbol(c)?),
                })
            }
            Symbol::Assigned => self.inlined(id, self.model.assignment_rules[id], None),
        }
    }

    fn rate_of(&self, id: &str) -> Result<Value, String> {
        let none = Ok(number_of(0.0));
        if self.locals.is_some_and(|locals| locals.contains_key(id)) {
            return none;
        }
        let symbol = self
            .model
            .symbols
            .get(id)
            .ok_or_else(|| format!("math reads `{id}`, which the model does not declare"))?;
        let per_size = match symbol {
            Symbol::Fixed(_)
            | Symbol::Covariate(_)
            | Symbol::Individual(_)
            | Symbol::Stoichiometry(_)
            | Symbol::Unread(_) => return none,
            Symbol::State { per_size, .. } => per_size,
            Symbol::Assigned if !moves(&self.symbol(id)?) => return none,
            Symbol::Assigned | Symbol::Rate => {
                return Err(format!(
                    "the rate of change of `{id}`, which a rule or a kinetic law sets, is not held"
                ))
            }
        };
        // A rate rule is the rate of the value as it is read.
        if let Some(rule) = self.model.rate_rules.get(id) {
            return self.inlined(&format!("the rate of {id}"), *rule, None);
        }
        let factor = self
            .model
            .species
            .get(id)
            .and_then(|species| species.conversion_factor.as_ref());
        let mut terms = Vec::new();
        for change in self.model.changes.get(id).into_iter().flatten() {
            let mut term = vec![number_of(change.sign)];
            term.push(match self.stoichiometry(change.reference)? {
                Stoichiometry::Number(n) => number_of(n),
                Stoichiometry::Expression(value) => value,
            });
            if let Some(factor) = factor {
                term.push(self.symbol(factor)?);
            }
            term.push(self.symbol(&change.reaction)?);
            terms.push(json!({"op": "multiply", "args": term}));
        }
        let amount = match terms.len() {
            0 => number_of(0.0),
            1 => terms.remove(0),
            _ => json!({"op": "add", "args": terms}),
        };
        let Some(compartment) = per_size else {
            return Ok(amount);
        };
        let size = self.symbol(compartment)?;
        let rate = quotient(amount, size.clone());
        Ok(match self.size_rate(compartment)? {
            None => rate,
            Some(change) => json!({"op": "subtract", "left": rate,
                "right": quotient(product(self.symbol(id)?, change), size)}),
        })
    }

    fn time(&self) -> Result<Value, String> {
        if self.initial {
            // The initial instant's own time, once: never a clock that runs on.
            self.translator.initial_time.set(true);
            return Ok(number_of(0.0));
        }
        match &self.model.time_unit {
            Some(unit) => Ok(json!({"op": "time", "unit": {"symbol": unit}})),
            None => Err(
                "the model reads time and declares no time unit UCUM can express: pass \
                 --time-unit"
                    .into(),
            ),
        }
    }
}

impl<'a, 'input> Model<'a, 'input> {
    /// A state's initial amount as an expression of the initial instant.
    fn initial_amount(
        &self,
        state: &str,
        context: &Context<'_, '_, 'a, 'input>,
    ) -> Result<Value, String> {
        let initial = Context {
            model: self,
            translator: context.translator,
            initial: true,
            locals: None,
            stack: std::cell::RefCell::new(context.stack.borrow().clone()),
        };
        if let Some(species) = self.species.get(state) {
            if let Some(math) = self.initial_assignments.get(state) {
                if initial.stack.borrow().iter().any(|s| s == state) {
                    return Err(format!("the initial assignment of `{state}` reads itself"));
                }
                initial.stack.borrow_mut().push(state.to_string());
                let value = context.translator.math(*math, &initial)?;
                return Ok(if species.only_substance {
                    value
                } else {
                    product(value, initial.symbol(&species.compartment)?)
                });
            }
            return match (species.initial_amount, species.initial_concentration) {
                (Some(a), _) => Ok(json!({"op": "constant", "value": a})),
                (None, Some(c)) => Ok(product(
                    match &species.concentration_parameter {
                        Some(p) => json!({"op": "fixed", "id": p}),
                        None => number_of(c),
                    },
                    initial.symbol(&species.compartment)?,
                )),
                (None, None) => Err(format!("species `{state}` has no initial value")),
            };
        }
        if let Some(math) = self.initial_assignments.get(state) {
            return context.translator.math(*math, &initial);
        }
        match self.parameter_values.get(state).copied().flatten() {
            Some(v) => Ok(json!({"op": "constant", "value": v})),
            None => Err(format!("`{state}` has no initial value")),
        }
    }
}

pub(crate) struct Certificate {
    entries: Vec<TranslationEntry>,
}

impl Certificate {
    pub(crate) fn add(
        &mut self,
        construct: impl Into<String>,
        class: TranslationClass,
        why: impl Into<String>,
    ) {
        self.entries.push(TranslationEntry {
            construct: construct.into(),
            class,
            explanation: why.into(),
        });
    }
}

/// How an `--observe` entry reads its symbol: `ID` as SBML math reads it, `amount(ID)` a
/// species' amount, `concentration(ID)` its amount over its compartment's size.
#[derive(Clone, Copy)]
enum ObservedReading<'r> {
    AsRead(&'r str),
    Amount(&'r str),
    Concentration(&'r str),
}

impl<'r> ObservedReading<'r> {
    fn parse(entry: &'r str) -> Self {
        let inner = |prefix: &str| {
            entry
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(')'))
                .map(str::trim)
        };
        if let Some(species) = inner("amount(") {
            Self::Amount(species)
        } else if let Some(species) = inner("concentration(") {
            Self::Concentration(species)
        } else {
            Self::AsRead(entry)
        }
    }

    fn describe(self) -> String {
        match self {
            Self::AsRead(symbol) => format!("{symbol} as SBML math reads it"),
            Self::Amount(species) => format!("the amount of {species}"),
            Self::Concentration(species) => format!("the concentration of {species}"),
        }
    }
}

/// A fresh id not in `taken`, from `base`.
pub(crate) fn fresh(base: String, taken: &mut BTreeSet<String>) -> String {
    let mut id = base;
    while taken.contains(&id) {
        id.push('_');
    }
    taken.insert(id.clone());
    id
}

/// Reads `text`, an SBML document, into a model package (see the module documentation).
pub fn import_sbml(text: &str, request: &SbmlImportRequest) -> Result<SbmlImport, String> {
    let document =
        Document::parse(text).map_err(|e| format!("the SBML document does not parse: {e}"))?;
    let root = document.root_element();
    if root.tag_name().name() != "sbml" {
        return Err(format!(
            "the root element is <{}>, not <sbml>",
            root.tag_name().name()
        ));
    }
    let level: u32 = root
        .attribute("level")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let version: u32 = root
        .attribute("version")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if !matches!((level, version), (3, 1) | (3, 2) | (2, 3..=5)) {
        return Err(format!(
            "SBML Level {level} Version {version} is not read: Level 3 Version 1 or 2 Core, or \
             Level 2 Version 3, 4 or 5"
        ));
    }
    let core = root.tag_name().namespace().unwrap_or("");
    if !CORE_NAMESPACES.contains(&core) {
        return Err(format!(
            "the document's namespace `{core}` is not an SBML core namespace"
        ));
    }
    let level3 = level == 3;
    let mut certificate = Certificate {
        entries: Vec::new(),
    };
    certificate.add(
        format!("SBML Level {level} Version {version} Core"),
        TranslationClass::Exact,
        "the document's declared level and version",
    );
    // Packages: a required one is refused, any other is lost.
    for attribute in root.attributes() {
        if attribute.name() == "required" && attribute.namespace().is_some_and(|ns| ns != core) {
            let ns = attribute.namespace().unwrap_or("");
            let used = document.descendants().any(|n| {
                n.tag_name().namespace() == Some(ns)
                    || (n != root && n.attributes().any(|a| a.namespace() == Some(ns)))
            });
            if !used {
                certificate.add(
                    format!("package {ns}"),
                    TranslationClass::Exact,
                    "named by the document, which uses nothing of it",
                );
                continue;
            }
            if attribute.value() == "true" {
                return Err(format!(
                    "the document requires the SBML package `{ns}`, which is not read"
                ));
            }
            certificate.add(
                format!("package {ns}"),
                TranslationClass::Lossy,
                "a package the document marks not required; its elements are not read",
            );
        }
    }
    let model = child(root, "model").ok_or_else(|| "the document has no <model>".to_string())?;
    let model_id = model.attribute("id").unwrap_or("sbml_model").to_string();
    // The factor from reaction extent to a species' substance, unless the species has its own.
    let model_conversion = model.attribute("conversionFactor").map(str::to_string);

    // Elements the subset refuses or loses.
    for element in elements(model) {
        match element.tag_name().name() {
            "listOfFunctionDefinitions"
            | "listOfUnitDefinitions"
            | "listOfCompartments"
            | "listOfSpecies"
            | "listOfParameters"
            | "listOfInitialAssignments"
            | "listOfRules"
            | "listOfReactions"
            | "listOfEvents" => {}
            "listOfConstraints" if elements(element).next().is_some() => certificate.add(
                "constraints",
                TranslationClass::Lossy,
                "the document's constraints are checks on a simulation; they are not carried",
            ),
            "listOfConstraints" | "listOfCompartmentTypes" | "listOfSpeciesTypes" => {}
            "notes" | "annotation" => {}
            other => {
                return Err(format!(
                    "the model element <{other}> is not in the subset read"
                ))
            }
        }
    }
    let annotated = document
        .descendants()
        .filter(|n| matches!(n.tag_name().name(), "annotation" | "notes"))
        .count();
    if annotated > 0 {
        certificate.add(
            "annotations and notes",
            TranslationClass::Lossy,
            format!(
                "{annotated} annotation or notes elements are metadata the package does not carry"
            ),
        );
    }

    // Units.
    let mut unit_definitions: BTreeMap<String, Option<String>> = BTreeMap::new();
    for definition in list(model, "listOfUnitDefinitions", "unitDefinition") {
        let id = id_of(definition)?;
        let mut parts = Vec::new();
        let mut expressible = true;
        for unit in list(definition, "listOfUnits", "unit") {
            let kind = unit.attribute("kind").unwrap_or("");
            let exponent = number(unit, "exponent")?.unwrap_or(1.0);
            let scale = number(unit, "scale")?.unwrap_or(0.0);
            let multiplier = number(unit, "multiplier")?.unwrap_or(1.0);
            if scale.fract() != 0.0 {
                expressible = false;
                break;
            }
            match ucum_unit(kind, exponent, scale as i64, multiplier) {
                Some(part) if part == "1" => {}
                Some(part) => parts.push(part),
                None => {
                    expressible = false;
                    break;
                }
            }
        }
        let symbol = if !expressible {
            None
        } else if parts.is_empty() {
            Some("1".to_string())
        } else {
            checked_unit(parts.join("."))
        };
        unit_definitions.insert(id, symbol);
    }
    let unit_of = |reference: Option<&str>| -> Option<String> {
        let reference = reference?;
        if let Some(defined) = unit_definitions.get(reference) {
            return defined.clone();
        }
        ucum_unit(reference, 1.0, 0, 1.0).and_then(checked_unit)
    };
    let mut unmapped_units = 0usize;
    let mut unit_or_one = |reference: Option<&str>| -> String {
        match unit_of(reference) {
            Some(u) => u,
            None => {
                unmapped_units += 1;
                "1".to_string()
            }
        }
    };
    let time_unit = match &request.time_unit {
        Some(u) => {
            Some(checked_unit(u.clone()).ok_or_else(|| format!("--time-unit `{u}` is not UCUM"))?)
        }
        None => unit_of(model.attribute("timeUnits")),
    };

    // Function definitions.
    let mut functions: BTreeMap<String, Lambda> = BTreeMap::new();
    for definition in list(model, "listOfFunctionDefinitions", "functionDefinition") {
        let id = id_of(definition)?;
        // Without math it defines nothing, and a call of it is refused.
        let Some(math) = child(definition, "math") else {
            continue;
        };
        let lambda = elements(math)
            .find(|n| n.tag_name().name() == "lambda")
            .ok_or_else(|| format!("function definition `{id}` is not a lambda"))?;
        let mut parameters = Vec::new();
        let mut body = None;
        for part in elements(lambda) {
            if part.tag_name().name() == "bvar" {
                let ci = child(part, "ci")
                    .ok_or_else(|| format!("function `{id}`: a <bvar> without <ci>"))?;
                parameters.push(ci.text().unwrap_or("").trim().to_string());
            } else {
                body = Some(part);
            }
        }
        let body = body.ok_or_else(|| format!("function definition `{id}` has no body"))?;
        functions.insert(id, Lambda { parameters, body });
    }

    // Rules and initial assignments.
    let mut assignment_rules = BTreeMap::new();
    let mut rate_rules = BTreeMap::new();
    let mut algebraic_rules: Vec<Node> = Vec::new();
    for rule in child(model, "listOfRules")
        .map(|l| elements(l).collect::<Vec<_>>())
        .unwrap_or_default()
    {
        let kind = rule.tag_name().name();
        let variable = rule.attribute("variable").map(str::to_string);
        let math = child(rule, "math");
        match (kind, variable, math) {
            ("assignmentRule", Some(v), Some(m)) => {
                assignment_rules.insert(v, m);
            }
            ("rateRule", Some(v), Some(m)) => {
                rate_rules.insert(v, m);
            }
            // Issue #22: each algebraic rule is a constraint `0 = g` of the component.
            ("algebraicRule", _, Some(m)) => algebraic_rules.push(m),
            ("assignmentRule" | "rateRule" | "algebraicRule", v, None) => certificate.add(
                format!("{kind} {}", v.unwrap_or_default()),
                TranslationClass::EquivalentRewrite,
                WITHOUT_MATH,
            ),
            (other, _, _) => return Err(format!("the rule <{other}> is not read")),
        }
    }
    let mut initial_assignments = BTreeMap::new();
    for assignment in list(model, "listOfInitialAssignments", "initialAssignment") {
        let symbol = assignment
            .attribute("symbol")
            .ok_or_else(|| "an initial assignment without a symbol".to_string())?;
        match child(assignment, "math") {
            Some(math) => {
                initial_assignments.insert(symbol.to_string(), math);
            }
            None => certificate.add(
                format!("initial assignment {symbol}"),
                TranslationClass::EquivalentRewrite,
                WITHOUT_MATH,
            ),
        }
    }
    // The symbols an event changes are states, whatever else they are (issue #479).
    let changed: BTreeSet<String> = crate::sbml_events::changed(model);
    if !changed.is_empty() && !algebraic_rules.is_empty() {
        return Err("events beside an algebraic rule are not read".into());
    }
    // Issue #22: the symbols the algebraic rules read, through the assignment rules they read,
    // and the species a reaction changes; an undetermined symbol among the first is an
    // algebraic variable. Nothing here runs for a model with no algebraic rule.
    let mut algebraic_reads: BTreeSet<String> = BTreeSet::new();
    let mut reacting: BTreeSet<String> = BTreeSet::new();
    if !algebraic_rules.is_empty() {
        let mut pending: Vec<Node> = algebraic_rules.clone();
        while let Some(math) = pending.pop() {
            for name in math
                .descendants()
                .filter(|n| n.tag_name().name() == "ci")
                .map(|n| n.text().unwrap_or("").trim().to_string())
            {
                if algebraic_reads.insert(name.clone()) {
                    if let Some(rule) = assignment_rules.get(&name) {
                        pending.push(*rule);
                    }
                }
            }
        }
        for reaction in list(model, "listOfReactions", "reaction") {
            for side in ["listOfReactants", "listOfProducts"] {
                for reference in list(reaction, side, "speciesReference") {
                    if let Some(species) = reference.attribute("species") {
                        reacting.insert(species.to_string());
                    }
                }
            }
        }
    }
    let undetermined = |id: &str| {
        algebraic_reads.contains(id)
            && !assignment_rules.contains_key(id)
            && !rate_rules.contains_key(id)
            && !initial_assignments.contains_key(id)
    };
    // `(id, unit, guess)` of each algebraic variable; a species' guess is filled in below.
    let mut algebraic_variables: Vec<(String, String, Option<f64>)> = Vec::new();

    // Compartments, parameters, species.
    // Every id the document declares, so a generated id never takes one.
    let mut taken: BTreeSet<String> = document
        .descendants()
        .filter_map(|n| n.attribute("id").map(str::to_string))
        .collect();
    let mut symbols: BTreeMap<String, Symbol> = BTreeMap::new();
    let mut parameters: Vec<Value> = Vec::new();
    let mut individual_parameters: Vec<(String, String, Node)> = Vec::new();
    let mut parameter_values: BTreeMap<String, Option<f64>> = BTreeMap::new();
    let mut compartments = BTreeSet::new();
    // The compartments, the parameters and the stoichiometries held as states.
    let mut held_sizes: Vec<String> = Vec::new();
    let mut held_parameters: Vec<String> = Vec::new();
    let mut held_stoichiometries: Vec<String> = Vec::new();
    let mut compartment_units: BTreeMap<String, String> = BTreeMap::new();
    let mut parameter_units: BTreeMap<String, String> = BTreeMap::new();
    let mut covariate_units: BTreeMap<String, String> = BTreeMap::new();
    for compartment in list(model, "listOfCompartments", "compartment") {
        let id = id_of(compartment)?;
        taken.insert(id.clone());
        compartments.insert(id.clone());
        let constant = boolean(compartment, "constant", (!level3).then_some(true))?;
        // One declared `constant="false"` that nothing changes keeps its size.
        if !constant
            && algebraic_reads.contains(&id)
            && !rate_rules.contains_key(&id)
            && !assignment_rules.contains_key(&id)
        {
            return Err(format!(
                "compartment `{id}`'s size is left to an algebraic rule, which is not read"
            ));
        }
        let unit = unit_or_one(
            compartment
                .attribute("units")
                .or(model.attribute("volumeUnits")),
        );
        compartment_units.insert(id.clone(), unit.clone());
        parameter_units.insert(id.clone(), unit.clone());
        if assignment_rules.contains_key(&id) {
            symbols.insert(id.clone(), Symbol::Assigned);
            continue;
        }
        let held = rate_rules.contains_key(&id) || changed.contains(&id);
        if held {
            held_sizes.push(id.clone());
            symbols.insert(
                id.clone(),
                Symbol::State {
                    state: id.clone(),
                    per_size: None,
                    from: None,
                },
            );
        }
        if !held && initial_assignments.contains_key(&id) {
            symbols.insert(id.clone(), Symbol::Individual(id.clone()));
            individual_parameters.push((id.clone(), unit, initial_assignments[&id]));
            continue;
        }
        let size = number(compartment, "size")?
            .or(if level3 {
                None
            } else {
                number(compartment, "volume")?
            })
            .or(if level3 { None } else { Some(1.0) });
        if held {
            parameter_values.insert(id, size);
            continue;
        }
        let Some(size) = size else {
            let unread = format!("the size of compartment `{id}`, which declares none");
            symbols.insert(id, Symbol::Unread(unread));
            continue;
        };
        parameters.push(json!({"id": id, "value": size, "unit": {"symbol": unit},
                               "domain": "positive", "role": "structural"}));
        symbols.insert(id.clone(), Symbol::Fixed(id));
    }
    for parameter in list(model, "listOfParameters", "parameter") {
        let id = id_of(parameter)?;
        taken.insert(id.clone());
        let value = number(parameter, "value")?;
        parameter_values.insert(id.clone(), value);
        let unit = unit_or_one(parameter.attribute("units"));
        parameter_units.insert(id.clone(), unit.clone());
        if assignment_rules.contains_key(&id) {
            symbols.insert(id.clone(), Symbol::Assigned);
        } else if rate_rules.contains_key(&id) || changed.contains(&id) {
            // A state starts at no negative number: a value that does, or may, is held as its
            // displacement from where it starts.
            let from = match initial_assignments.get(&id) {
                Some(math) if changed.contains(&id) => {
                    let start = fresh(format!("{id}_initial"), &mut taken);
                    individual_parameters.push((start.clone(), unit, *math));
                    Some(json!({"op": "individual", "id": start}))
                }
                None if value.is_some_and(|v| v < 0.0) => {
                    let start = fresh(format!("{id}_initial"), &mut taken);
                    parameters.push(json!({"id": start, "value": value,
                        "unit": {"symbol": unit}, "domain": "real", "role": "structural"}));
                    Some(json!({"op": "fixed", "id": start}))
                }
                _ => None,
            };
            if !rate_rules.contains_key(&id) {
                held_parameters.push(id.clone());
            }
            symbols.insert(
                id.clone(),
                Symbol::State {
                    state: id.clone(),
                    per_size: None,
                    from,
                },
            );
        } else if initial_assignments.contains_key(&id) {
            symbols.insert(id.clone(), Symbol::Individual(id.clone()));
            individual_parameters.push((id.clone(), unit, initial_assignments[&id]));
        } else if undetermined(&id) && !boolean(parameter, "constant", (!level3).then_some(true))? {
            // A non-constant parameter only an algebraic rule determines (issue #22).
            symbols.insert(
                id.clone(),
                Symbol::State {
                    state: id.clone(),
                    per_size: None,
                    from: None,
                },
            );
            algebraic_variables.push((id.clone(), unit, Some(value.unwrap_or(0.0))));
        } else if request.covariates.contains(&id) {
            covariate_units.insert(id.clone(), unit);
            symbols.insert(id.clone(), Symbol::Covariate(id));
        } else {
            let value = value.ok_or_else(|| format!("parameter `{id}` has no value"))?;
            parameters.push(json!({"id": id, "value": value, "unit": {"symbol": unit},
                                   "domain": "real", "role": "structural"}));
            symbols.insert(id.clone(), Symbol::Fixed(id));
        }
    }
    if let Some(both) = request.covariates.iter().find(|id| changed.contains(*id)) {
        return Err(format!(
            "`{both}` is to be read as a covariate, but an event changes it"
        ));
    }
    if let Some(missing) = request
        .covariates
        .iter()
        .find(|id| !covariate_units.contains_key(*id))
    {
        return Err(format!(
            "`{missing}` is to be read as a covariate, but it is not a constant parameter of the \
             model"
        ));
    }
    let mut species_map: BTreeMap<String, Species> = BTreeMap::new();
    let mut states: Vec<String> = Vec::new();
    for species in list(model, "listOfSpecies", "species") {
        let id = id_of(species)?;
        taken.insert(id.clone());
        let compartment = species
            .attribute("compartment")
            .ok_or_else(|| format!("species `{id}` names no compartment"))?
            .to_string();
        if !compartments.contains(&compartment) {
            return Err(format!(
                "species `{id}` is in `{compartment}`, which is not declared"
            ));
        }
        let substance_unit = unit_or_one(
            species
                .attribute("substanceUnits")
                .or(model.attribute("substanceUnits")),
        );
        let initial_concentration = number(species, "initialConcentration")?;
        let concentration_parameter = match initial_concentration {
            Some(c) if !initial_assignments.contains_key(&id) => {
                let size_unit = &compartment_units[&compartment];
                let unit = match (substance_unit.as_str(), size_unit.as_str()) {
                    (s, "1") => s.to_string(),
                    ("1", z) => format!("/({z})"),
                    (s, z) => format!("({s})/({z})"),
                };
                let unit = checked_unit(unit).unwrap_or_else(|| "1".to_string());
                let parameter = fresh(format!("{id}_initial_concentration"), &mut taken);
                parameters.push(
                    json!({"id": parameter, "value": c, "unit": {"symbol": unit},
                                       "domain": "real", "role": "structural"}),
                );
                Some(parameter)
            }
            _ => None,
        };
        let entry = Species {
            compartment: compartment.clone(),
            initial_amount: number(species, "initialAmount")?,
            initial_concentration,
            concentration_parameter,
            substance_unit,
            only_substance: boolean(species, "hasOnlySubstanceUnits", (!level3).then_some(false))?,
            boundary: boolean(species, "boundaryCondition", (!level3).then_some(false))?,
            constant: boolean(species, "constant", (!level3).then_some(false))?,
            conversion_factor: species
                .attribute("conversionFactor")
                .map(str::to_string)
                .or_else(|| model_conversion.clone()),
        };
        let per_size = (!entry.only_substance).then(|| compartment.clone());
        let symbol = if assignment_rules.contains_key(&id) {
            Symbol::Assigned
        } else if undetermined(&id)
            && !entry.constant
            && (entry.boundary || !reacting.contains(&id))
        {
            // A species no reaction or rule changes, which an algebraic rule determines (issue
            // #22): an algebraic variable held in amount, as a state is. Its guess is its
            // declared initial amount, or concentration times its compartment's size.
            let size = parameters
                .iter()
                .find(|p| p["id"] == json!(compartment))
                .and_then(|p| p["value"].as_f64());
            let guess = entry
                .initial_amount
                .or(entry.initial_concentration.zip(size).map(|(c, s)| c * s));
            algebraic_variables.push((id.clone(), entry.substance_unit.clone(), guess));
            Symbol::State {
                state: id.clone(),
                per_size,
                from: None,
            }
        } else if rate_rules.contains_key(&id) || !(entry.constant || entry.boundary) {
            states.push(id.clone());
            Symbol::State {
                state: id.clone(),
                per_size,
                from: None,
            }
        } else {
            // A constant or boundary species no rule changes: a state no reaction changes, read
            // as SBML reads it. Held as a state of zero derivative so its initial value (an amount,
            // a concentration or an initial assignment) is read exactly as any other state's.
            states.push(id.clone());
            Symbol::State {
                state: id.clone(),
                per_size,
                from: None,
            }
        };
        symbols.insert(id.clone(), symbol);
        species_map.insert(id, entry);
    }
    // A reaction's id reads its rate, and a species reference's id its stoichiometry.
    let mut changes: BTreeMap<String, Vec<Change>> = BTreeMap::new();
    for reaction in list(model, "listOfReactions", "reaction") {
        let id = id_of(reaction)?;
        symbols.insert(id.clone(), Symbol::Rate);
        for (side, sign) in [("listOfReactants", -1.0), ("listOfProducts", 1.0)] {
            for reference in list(reaction, side, "speciesReference") {
                if let Some(species) = reference.attribute("species") {
                    if species_map.get(species).is_some_and(|s| !s.boundary) {
                        changes
                            .entry(species.to_string())
                            .or_default()
                            .push(Change {
                                reaction: id.clone(),
                                sign,
                                reference,
                            });
                    }
                }
                let Some(reference_id) = reference.attribute("id") else {
                    continue;
                };
                let symbol = if child(reference, "stoichiometryMath").is_some()
                    || (algebraic_reads.contains(reference_id)
                        && !rate_rules.contains_key(reference_id)
                        && level3
                        && !boolean(reference, "constant", Some(true))?)
                {
                    Symbol::Unread(format!("the variable stoichiometry `{reference_id}`"))
                } else if rate_rules.contains_key(reference_id) || changed.contains(reference_id) {
                    parameter_values.insert(
                        reference_id.to_string(),
                        number(reference, "stoichiometry")?.or((!level3).then_some(1.0)),
                    );
                    held_stoichiometries.push(reference_id.to_string());
                    Symbol::State {
                        state: reference_id.to_string(),
                        per_size: None,
                        from: None,
                    }
                } else if assignment_rules.contains_key(reference_id) {
                    Symbol::Assigned
                } else if let Some(math) = initial_assignments.get(reference_id) {
                    individual_parameters.push((reference_id.to_string(), "1".into(), *math));
                    Symbol::Individual(reference_id.to_string())
                } else {
                    match number(reference, "stoichiometry")?.or((!level3).then_some(1.0)) {
                        Some(n) => Symbol::Stoichiometry(n),
                        None => Symbol::Unread(format!("the stoichiometry `{reference_id}`")),
                    }
                };
                symbols.insert(reference_id.to_string(), symbol);
            }
        }
    }
    for variable in rate_rules.keys() {
        if species_map.contains_key(variable) {
            continue;
        }
        if !matches!(symbols.get(variable), Some(Symbol::State { .. })) {
            return Err(format!(
                "a rate rule names `{variable}`, which is not a species, a parameter, a \
                 compartment or a stoichiometry"
            ));
        }
        states.push(variable.clone());
    }
    for variable in held_parameters
        .iter()
        .chain(&held_sizes)
        .chain(&held_stoichiometries)
    {
        if !states.contains(variable) {
            states.push(variable.clone());
        }
    }
    let no_state = states.is_empty();
    if no_state {
        states.push(fresh("no_state".to_string(), &mut taken));
        certificate.add(
            "no state",
            TranslationClass::EquivalentRewrite,
            format!(
                "nothing in the model changes by a rate, and a component has at least one state: \
                 `{}` stays zero and nothing reads it",
                states[0]
            ),
        );
    }
    // Each reaction's law and local parameters, before anything reads a rate.
    let mut kinetic_laws = BTreeMap::new();
    for reaction in list(model, "listOfReactions", "reaction") {
        let id = id_of(reaction)?;
        let Some(law) = child(reaction, "kineticLaw") else {
            continue;
        };
        let mut locals: BTreeMap<String, Value> = BTreeMap::new();
        let local_nodes = list(law, "listOfLocalParameters", "localParameter")
            .into_iter()
            .chain(list(law, "listOfParameters", "parameter"));
        for local in local_nodes {
            let local_id = id_of(local)?;
            let value = number(local, "value")?.ok_or_else(|| {
                format!("reaction `{id}`: local parameter `{local_id}` has no value")
            })?;
            let unit = unit_or_one(local.attribute("units"));
            let global = fresh(format!("{id}_{local_id}"), &mut taken);
            parameters.push(
                json!({"id": global, "value": value, "unit": {"symbol": unit},
                                   "domain": "real", "role": "structural"}),
            );
            locals.insert(local_id, json!({"op": "fixed", "id": global}));
        }
        if let Some(math) = child(law, "math") {
            kinetic_laws.insert(id, (math, locals));
        }
    }
    let model_view = Model {
        symbols,
        level3,
        rate_rules,
        kinetic_laws,
        changes,
        assignment_rules,
        initial_assignments,
        species: species_map,
        parameter_values,
        parameter_units,
        time_unit,
    };
    let translator = Translator {
        functions: &functions,
        initial_time: std::cell::Cell::new(false),
    };
    macro_rules! dynamics {
        ($locals:expr, $initial:expr) => {
            Context {
                model: &model_view,
                translator: &translator,
                initial: $initial,
                locals: $locals,
                stack: std::cell::RefCell::new(Vec::new()),
            }
        };
    }

    // Algebraic rules (issue #22): each a constraint `0 = g` of the component, the symbols they
    // leave undetermined its algebraic variables. The compiler matches each constraint to a
    // variable it reads and refuses a system that is not of index one by name.
    let mut algebraic: Vec<Value> = Vec::new();
    if algebraic_rules.len() != algebraic_variables.len() {
        return Err(format!(
            "the model's {} algebraic rule(s) leave {} symbol(s) undetermined ({}): an index-one \
             system determines one algebraic variable per rule, a non-constant species or \
             parameter no reaction or other rule sets, so these rules are not read (issue #22)",
            algebraic_rules.len(),
            algebraic_variables.len(),
            if algebraic_variables.is_empty() {
                "none".to_string()
            } else {
                algebraic_variables
                    .iter()
                    .map(|(id, _, _)| id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        ));
    }
    for (math, (id, unit, guess)) in algebraic_rules.iter().zip(&algebraic_variables) {
        let constraint = translator
            .math(*math, &dynamics!(None, false))
            .map_err(|e| format!("the algebraic rule determining `{id}`: {e}"))?;
        let mut variable = json!({"id": id, "unit": {"symbol": unit}, "constraint": constraint});
        if let Some(guess) = guess {
            variable["guess"] = json!(guess);
        }
        algebraic.push(variable);
    }
    if !algebraic.is_empty() {
        certificate.add(
            "algebraic rules",
            TranslationClass::EquivalentRewrite,
            format!(
                "each algebraic rule is a constraint 0 = g of the generic_ode component and the \
                 symbols they leave undetermined ({}) its algebraic variables, solved from the \
                 constraints wherever the dynamics are evaluated (issue #22); their declared \
                 initial values are only where the consistent start's Newton begins",
                algebraic_variables
                    .iter()
                    .map(|(id, _, _)| id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    // Reactions.
    let mut reactions: Vec<Value> = Vec::new();
    let mut reaction_ids: BTreeSet<String> = BTreeSet::new();
    for reaction in list(model, "listOfReactions", "reaction") {
        let id = id_of(reaction)?;
        if boolean(reaction, "fast", Some(false))? {
            return Err(format!(
                "reaction `{id}` is fast (an algebraic equilibrium), which is not read"
            ));
        }
        // What the reaction changes, by the factor its extent is converted with: numbers merge into
        // one stoichiometry per factor, and each assigned stoichiometry is a term of its own.
        let mut numeric: BTreeMap<Option<String>, BTreeMap<String, f64>> = BTreeMap::new();
        let mut assigned: Vec<(Option<String>, String, f64, Value)> = Vec::new();
        for (side, sign) in [("listOfReactants", -1.0), ("listOfProducts", 1.0)] {
            for reference in list(reaction, side, "speciesReference") {
                let species = reference.attribute("species").ok_or_else(|| {
                    format!("reaction `{id}`: a species reference without a species")
                })?;
                let named =
                    |e: String| format!("reaction `{id}`: the stoichiometry of `{species}`: {e}");
                let amount = dynamics!(None, false)
                    .stoichiometry(reference)
                    .map_err(named)?;
                let entry = model_view.species.get(species).ok_or_else(|| {
                    format!("reaction `{id}` names `{species}`, which is not a species")
                })?;
                if entry.boundary {
                    continue;
                }
                if entry.constant {
                    return Err(format!(
                        "reaction `{id}` changes `{species}`, a constant species that is not a \
                         boundary condition"
                    ));
                }
                let factor = entry.conversion_factor.clone();
                match amount {
                    Stoichiometry::Number(n) => {
                        *numeric
                            .entry(factor)
                            .or_default()
                            .entry(species.to_string())
                            .or_insert(0.0) += sign * n;
                    }
                    Stoichiometry::Expression(value) => {
                        assigned.push((factor, species.to_string(), sign, value));
                    }
                }
            }
        }
        for changes in numeric.values_mut() {
            changes.retain(|_, n| *n != 0.0);
        }
        numeric.retain(|_, changes| !changes.is_empty());
        let (math, locals) = model_view
            .kinetic_laws
            .get(&id)
            .ok_or_else(|| format!("reaction `{id}` has no kinetic law with math"))?;
        let context = dynamics!(Some(locals), false);
        context.stack.borrow_mut().push(id.clone());
        let rate = translator
            .math(*math, &context)
            .map_err(|e| format!("reaction `{id}`: {e}"))?;
        if numeric.is_empty() && assigned.is_empty() {
            certificate.add(
                format!("reaction {id}"),
                TranslationClass::EquivalentRewrite,
                "changes no state (only boundary species): not declared",
            );
            continue;
        }
        // `d amount / dt = factor * stoichiometry * rate`: a factor or an assigned stoichiometry
        // is read into the rate, where its parameters keep their derivatives, so the part of the
        // reaction it applies to is a declared reaction of its own.
        let read_in = !assigned.is_empty() || numeric.keys().any(Option::is_some);
        let parts = numeric
            .into_iter()
            .map(|(factor, changes)| (factor, changes, None))
            .chain(assigned.into_iter().map(|(factor, species, sign, value)| {
                (factor, BTreeMap::from([(species, sign)]), Some(value))
            }));
        for (k, (factor, changes, multiple)) in parts.enumerate() {
            let mut factors: Vec<Value> = multiple.into_iter().collect();
            if let Some(factor) = factor {
                if !matches!(
                    model_view.symbols.get(&factor),
                    Some(Symbol::Fixed(_) | Symbol::Individual(_) | Symbol::Covariate(_))
                ) {
                    return Err(format!(
                        "reaction `{id}`: the conversion factor `{factor}` is not a constant \
                         parameter"
                    ));
                }
                factors.push(dynamics!(None, false).symbol(&factor)?);
            }
            let part_rate = if factors.is_empty() {
                rate.clone()
            } else {
                factors.push(rate.clone());
                json!({"op": "multiply", "args": factors})
            };
            let part = if k == 0 {
                id.clone()
            } else {
                fresh(format!("{id}_part_{}", k + 1), &mut taken)
            };
            reaction_ids.insert(part.clone());
            reactions.push(json!({"id": part, "stoichiometry": changes,
                                  "rate": {"kind": "expression", "expression": part_rate}}));
        }
        if read_in {
            certificate.add(
                format!("reaction {id}"),
                TranslationClass::EquivalentRewrite,
                "its conversion factors and assigned stoichiometries multiply its rate, one \
                 declared reaction for each group of species they apply to",
            );
        }
    }
    // Rate rules as one-state reactions.
    for (variable, math) in &model_view.rate_rules {
        let named = |e: String| format!("the rate rule of `{variable}`: {e}");
        let context = dynamics!(None, false);
        let mut rate = translator.math(*math, &context).map_err(named)?;
        if let Some(species) = model_view.species.get(variable) {
            if !species.only_substance {
                // `d(c V) = V dc + c dV`: the rule is the rate of the concentration.
                let size = context.symbol(&species.compartment).map_err(named)?;
                rate = product(rate, size);
                if let Some(change) = context.size_rate(&species.compartment).map_err(named)? {
                    let concentration = context.symbol(variable).map_err(named)?;
                    rate = json!({"op": "add", "args": [rate, product(concentration, change)]});
                }
            }
        }
        let id = fresh(format!("rate_rule_{variable}"), &mut reaction_ids);
        reactions.push(json!({"id": id, "stoichiometry": {variable.clone(): 1.0},
                              "rate": {"kind": "expression", "expression": rate}}));
        certificate.add(
            format!("rate rule {variable}"),
            TranslationClass::EquivalentRewrite,
            "a rate rule is declared as a one-state reaction of stoichiometry one whose rate is \
             the rule (in amount per time)",
        );
    }
    // Derivatives as N v, through the grammar's own writer, so the compiler's proof holds.
    let typed: Vec<mantra_model::reactions::Reaction> = reactions
        .iter()
        .map(|r| {
            serde_json::from_value(r.clone())
                .map_err(|e| format!("a reaction does not read back: {e}"))
        })
        .collect::<Result<_, _>>()?;
    let derivatives: Vec<Value> = states
        .iter()
        .map(|s| {
            serde_json::to_value(mantra_model::reactions::derivative_from_reactions(
                &mantra_types::SemanticId(s.clone()),
                &typed,
            ))
            .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;

    // Initial state.
    let mut individuals: Vec<Value> = Vec::new();
    for (id, unit, math) in &individual_parameters {
        let expression = translator
            .math(*math, &dynamics!(None, true))
            .map_err(|e| format!("the initial assignment of `{id}`: {e}"))?;
        individuals.push(json!({"id": id, "unit": {"symbol": unit}, "expression": expression}));
    }
    let mut initial_state = serde_json::Map::new();
    let probe = dynamics!(None, true);
    for state in &states {
        let displaced = matches!(
            model_view.symbols.get(state),
            Some(Symbol::State { from: Some(_), .. })
        );
        if no_state || displaced {
            continue;
        }
        let amount = model_view.initial_amount(state, &probe)?;
        let source = match amount.get("op").and_then(Value::as_str) {
            Some("constant") => json!({"source": "literal", "value": amount["value"].clone()}),
            _ => {
                let id = fresh(format!("{state}_initial_amount"), &mut taken);
                let unit = match model_view.species.get(state) {
                    Some(species) => species.substance_unit.clone(),
                    None => model_view
                        .parameter_units
                        .get(state)
                        .cloned()
                        .unwrap_or_else(|| "1".to_string()),
                };
                individuals.push(json!({"id": id, "unit": {"symbol": unit}, "expression": amount}));
                json!({"source": "individual", "id": id})
            }
        };
        initial_state.insert(state.clone(), source);
    }

    let rules = crate::sbml_events::rules(
        model,
        &model_view,
        &translator,
        level3,
        &mut taken,
        &mut certificate,
    )?;

    // Observations and dosing: declared by the import.
    if request.observe.is_empty() {
        return Err(
            "SBML has no observation model: name at least one observed symbol (--observe ID)"
                .into(),
        );
    }
    let mut declared = Vec::new();
    let mut outputs = Vec::new();
    let mut endpoints = Vec::new();
    for observed in &request.observe {
        let reading = ObservedReading::parse(observed);
        let expression = match reading {
            ObservedReading::AsRead(symbol) => dynamics!(None, false).symbol(symbol),
            ObservedReading::Amount(species) | ObservedReading::Concentration(species) => {
                match model_view.species.get(species) {
                    Some(declared) => {
                        // A state is held in amount; any other species (one a rule sets) is
                        // read as SBML math reads it and scaled by its compartment's size.
                        let context = dynamics!(None, false);
                        let amount = match model_view.symbols.get(species) {
                            Some(Symbol::State { state, .. }) => {
                                Ok(json!({"op": "state", "id": state}))
                            }
                            _ if declared.only_substance => context.symbol(species),
                            _ => context.symbol(species).and_then(|value| {
                                Ok(json!({"op": "multiply", "args": [
                                    value, context.symbol(&declared.compartment)?]}))
                            }),
                        };
                        if matches!(reading, ObservedReading::Amount(_)) {
                            amount
                        } else {
                            amount.and_then(|amount| {
                                Ok(json!({"op": "divide", "numerator": amount,
                                          "denominator": context
                                              .symbol(&declared.compartment)?}))
                            })
                        }
                    }
                    None => Err(format!("`{species}` is not a species")),
                }
            }
        }
        .map_err(|e| format!("--observe {observed}: {e}"))?;
        let id = match reading {
            // A parameter or compartment keeps its id for the parameter: the output is renamed.
            ObservedReading::AsRead(symbol)
                if matches!(
                    model_view.symbols.get(symbol),
                    Some(Symbol::Fixed(_) | Symbol::Individual(_))
                ) || model_view.kinetic_laws.contains_key(symbol) =>
            {
                fresh(format!("{symbol}_observed"), &mut taken)
            }
            ObservedReading::AsRead(symbol) => symbol.to_string(),
            ObservedReading::Amount(species) => fresh(format!("{species}_amount"), &mut taken),
            ObservedReading::Concentration(species) => {
                fresh(format!("{species}_concentration"), &mut taken)
            }
        };
        let sd = fresh(format!("SD_{id}"), &mut taken);
        outputs.push(json!({"id": id, "expression": expression}));
        endpoints.push(json!({"id": id, "component": model_id,
                              "prediction": {"output": {"id": id}},
                              "likelihood": {"kind": "additive_normal", "sigma_add": sd}}));
        parameters.push(json!({"id": sd, "value": 1.0, "unit": {"symbol": "1"},
                               "domain": "positive", "role": "residual"}));
        declared.push(format!(
            "endpoint {id} ({}): an additive normal error with SD {sd} = 1, to be set by the \
             caller",
            reading.describe()
        ));
    }
    let mut translated = BTreeMap::new();
    for symbol in &request.translate {
        translated.insert(symbol.clone(), dynamics!(None, false).symbol(symbol)?);
    }
    let dose = match &request.dose_compartment {
        Some(d) if states.contains(d) => d.clone(),
        Some(d) => {
            return Err(format!(
                "--dose-compartment `{d}` is not a state of the import"
            ))
        }
        None => states[0].clone(),
    };
    declared.push(format!("dosing: doses enter state {dose} as amounts"));
    if unmapped_units > 0 {
        // Units checked on some declarations and not others would refuse a consistent model at
        // the first expression mixing the two: every declaration is declared `1` instead.
        for declaration in parameters
            .iter_mut()
            .chain(individuals.iter_mut())
            .chain(algebraic.iter_mut())
        {
            declaration["unit"] = json!({"symbol": "1"});
        }
        certificate.add(
            "units",
            TranslationClass::Lossy,
            format!(
                "{unmapped_units} declarations carry no SBML unit or one UCUM cannot express, so \
                 units cannot be checked across the model: every parameter is declared \
                 dimensionless (\"1\") and no unit is checked"
            ),
        );
    }
    if !parameters.iter().any(|p| p["role"] == "structural") {
        let id = fresh("no_parameter".to_string(), &mut taken);
        parameters.push(json!({"id": id, "value": 1.0, "unit": {"symbol": "1"},
                               "domain": "real", "role": "structural"}));
        declared.push(format!(
            "parameter {id}: the model has none, and a package declares at least one; nothing \
             reads it"
        ));
    }
    let mut component = json!({
        "kind": "generic_ode", "id": model_id, "compartments": states,
        "derivatives": derivatives,
        "dosing": {"mode": "direct", "dose_compartment": dose},
    });
    if !initial_state.is_empty() {
        component["initial_state"] = Value::Object(initial_state);
    }
    if !reactions.is_empty() {
        component["reactions"] = Value::Array(reactions);
    }
    if !algebraic.is_empty() {
        component["algebraic"] = Value::Array(algebraic);
    }
    let mut package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters,
            "random_effects": [],
            "individual_parameters": individuals,
            "components": [component],
            "interface": {"outputs": outputs},
            "endpoints": endpoints,
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode"],
        "extensions": {},
    });
    if !rules.is_empty() {
        package["scientific_model"]["model_events"] = Value::Array(rules);
    }
    if let Some(unit) = model_view.time_unit.as_ref().filter(|_| unmapped_units > 0) {
        // Beside dimensionless parameters the time is read as the number it is in its unit.
        let number = fresh("per_time_unit".to_string(), &mut taken);
        let mut read = time_as_number(&mut package["scientific_model"], &number);
        for expression in translated.values_mut() {
            read |= time_as_number(expression, &number);
        }
        if read {
            if let Some(individuals) =
                package["scientific_model"]["individual_parameters"].as_array_mut()
            {
                individuals.push(
                    json!({"id": number, "unit": {"symbol": format!("/({unit})")},
                                        "expression": number_of(1.0)}),
                );
            }
        }
    }
    let reads_initial_time = translator.initial_time.get();
    if reads_initial_time {
        certificate.add(
            "the time in an initial value",
            TranslationClass::EquivalentRewrite,
            "read once, where the simulation starts: 0",
        );
    }
    let lossy: Vec<&TranslationEntry> = certificate
        .entries
        .iter()
        .filter(|e| e.class == TranslationClass::Lossy)
        .collect();
    if !lossy.is_empty() && !request.allow_lossy {
        return Err(format!(
            "the translation is lossy ({}); pass --allow-lossy to accept it",
            lossy
                .iter()
                .map(|e| format!("{}: {}", e.construct, e.explanation))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    let source_hash = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
    let destination_hash = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_vec(&package).map_err(|e| e.to_string())?)
    );
    Ok(SbmlImport {
        package,
        certificate: TranslationCertificate {
            adapter: SBML_ADAPTER.into(),
            adapter_version: env!("CARGO_PKG_VERSION").into(),
            source_hash,
            destination_hash: Some(destination_hash),
            entries: certificate.entries,
            lossy_approved: request.allow_lossy,
        },
        level_version: (level, version),
        declared,
        time_unit: model_view.time_unit.clone(),
        covariate_units,
        translated,
        reads_initial_time,
    })
}
