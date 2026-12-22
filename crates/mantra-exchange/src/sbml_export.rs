//! SBML export (issue #329, slice 3): a model package with one `generic_ode` component written as
//! an SBML Level 3 Version 2 Core document (`docs/exchange.md`).
//!
//! **What maps.** Each state is a species held in amount (`hasOnlySubstanceUnits="true"`) in one
//! compartment of size one, `mantra_compartment`; its initial amount is the literal, or an initial
//! assignment reading the individual parameter. Declared reactions are SBML reactions whose
//! kinetic law is the reaction's flux in amount per time (`mantra_model::reactions::reaction_flux`),
//! their stoichiometry split into reactants and products; with no reactions, each state's
//! derivative is a rate rule. Fixed parameters are constant parameters; individual parameters are
//! constant parameters set by initial assignments; the interface's outputs are parameters set by
//! assignment rules. Units go to unit definitions where the UCUM symbol is a product of known
//! units with integer exponents and a decimal prefix.
//!
//! **What is refused by name.** Any component kind but `generic_ode` (or several), an expression
//! with no MathML form here (a covariate the request does not set, clocks other than event time,
//! data leaves, special functions, networks, linear algebra, a smoothed switch), an id that is not
//! an SBML `SId`, an input port, and every model section the export does not name.
//!
//! **Covariates the request sets** (the OMEX export's conditions) are constant parameters at the
//! values given, which a SED-ML model change sets per experiment: an equivalent rewrite for a
//! covariate constant over the solve, the only kind a QSP condition holds.
//!
//! **What is lossy.** SBML has no observation model, no dosing, no random effects and no parameter
//! domains: endpoints and their residual parameters, the dosing declaration, random effects (read
//! at zero, their mean) and domains are lost, each an entry the caller accepts with
//! `--allow-lossy`. So is a unit with no unit definition here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mantra_interop::{TranslationCertificate, TranslationClass, TranslationEntry};
use mantra_model::reactions::{reaction_flux, Reaction};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The adapter name an export certificate carries.
pub const SBML_EXPORT_ADAPTER: &str = "mantra.sbml-export";

/// The compartment every exported species lives in.
pub const EXPORT_COMPARTMENT: &str = "mantra_compartment";

/// What the caller accepts.
#[derive(Debug, Clone, Default)]
pub struct SbmlExportRequest {
    /// Accept the lossy entries (endpoints, dosing, random effects, domains, units).
    pub allow_lossy: bool,
    /// Covariates written as constant parameters at these values (a caller that sets each
    /// experiment's values itself, such as the OMEX export); every other covariate is refused.
    pub covariates: BTreeMap<String, f64>,
}

/// An export: the SBML document and its certificate.
#[derive(Debug, Clone)]
pub struct SbmlExport {
    pub document: String,
    pub certificate: TranslationCertificate,
    /// Each state's species id (its own, or `<id>_state` where an output has the state's id).
    pub species: BTreeMap<String, String>,
}

struct Writer {
    /// Random effects, read at zero where the export is lossy.
    random_effects: BTreeSet<String>,
    /// Covariates written as constant parameters.
    covariates: BTreeSet<String>,
    /// Each state's species id: its own, or a fresh one where an output has the state's id.
    species: std::cell::RefCell<BTreeMap<String, String>>,
    read_random_effect: std::cell::Cell<bool>,
}

fn sid(id: &str) -> Result<&str, String> {
    let mut chars = id.chars();
    let first = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    if first && chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Ok(id)
    } else {
        Err(format!("`{id}` is not an SBML identifier (SId)"))
    }
}

fn number(value: f64) -> Result<String, String> {
    if value.is_finite() {
        Ok(format!("<cn>{value:?}</cn>"))
    } else {
        Err(format!("the constant {value} is not finite"))
    }
}

impl Writer {
    fn math(&self, expression: &Value) -> Result<String, String> {
        let op = expression
            .get("op")
            .and_then(Value::as_str)
            .ok_or("an expression without an `op`")?;
        let one = |field: &str| -> Result<String, String> {
            self.math(
                expression
                    .get(field)
                    .ok_or_else(|| format!("`{op}` has no `{field}`"))?,
            )
        };
        let apply = |operator: &str, parts: Vec<String>| {
            format!("<apply><{operator}/>{}</apply>", parts.concat())
        };
        let identifier = |field: &str| -> Result<String, String> {
            let id = expression
                .get(field)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("`{op}` has no `{field}`"))?;
            Ok(format!("<ci>{}</ci>", sid(id)?))
        };
        Ok(match op {
            "constant" => number(
                expression
                    .get("value")
                    .and_then(Value::as_f64)
                    .ok_or("a constant without a value")?,
            )?,
            "fixed" | "individual" => identifier("id")?,
            "covariate" => {
                let id = expression.get("id").and_then(Value::as_str).unwrap_or("");
                if !self.covariates.contains(id) {
                    return Err(format!(
                        "the covariate `{id}` has no SBML form unless the caller sets its value"
                    ));
                }
                identifier("id")?
            }
            "state" => {
                let id = expression.get("id").and_then(Value::as_str).unwrap_or("");
                let species = self.species.borrow();
                format!(
                    "<ci>{}</ci>",
                    sid(species.get(id).map_or(id, String::as_str))?
                )
            }
            "random_effect" => {
                let id = expression.get("id").and_then(Value::as_str).unwrap_or("");
                if !self.random_effects.contains(id) {
                    return Err(format!("the random effect `{id}` is not declared"));
                }
                self.read_random_effect.set(true);
                "<cn>0</cn>".to_string()
            }
            "time" => "<csymbol encoding=\"text\" \
                       definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol>"
                .to_string(),
            "add" | "multiply" => {
                let args = expression
                    .get("args")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("`{op}` has no `args`"))?;
                let parts = args
                    .iter()
                    .map(|a| self.math(a))
                    .collect::<Result<Vec<_>, _>>()?;
                match parts.len() {
                    0 => number(if op == "add" { 0.0 } else { 1.0 })?,
                    1 => parts.into_iter().next().unwrap_or_default(),
                    _ => apply(if op == "add" { "plus" } else { "times" }, parts),
                }
            }
            "subtract" => apply("minus", vec![one("left")?, one("right")?]),
            "divide" => apply("divide", vec![one("numerator")?, one("denominator")?]),
            "pow" => apply("power", vec![one("base")?, one("exponent")?]),
            "min" | "max" => apply(op, vec![one("left")?, one("right")?]),
            "negate" => apply("minus", vec![one("arg")?]),
            "sqrt" => apply("root", vec![one("arg")?]),
            "log" => apply("ln", vec![one("arg")?]),
            "exp" | "abs" | "sin" | "cos" | "tan" | "sinh" | "cosh" | "tanh" => {
                apply(op, vec![one("arg")?])
            }
            "asin" | "acos" | "atan" | "asinh" | "acosh" | "atanh" => {
                apply(&format!("arc{}", &op[1..]), vec![one("arg")?])
            }
            "select" => {
                if expression.get("smoothing").is_some_and(|s| !s.is_null()) {
                    return Err("a smoothed switch has no SBML form".into());
                }
                let comparison = match expression.get("cmp").and_then(Value::as_str) {
                    Some("eq") => "eq",
                    Some("gt") => "gt",
                    Some("ge") => "geq",
                    other => return Err(format!("the comparison {other:?} is not written")),
                };
                format!(
                    "<piecewise><piece>{}{}</piece><otherwise>{}</otherwise></piecewise>",
                    one("then")?,
                    apply(comparison, vec![one("lhs")?, one("rhs")?]),
                    one("otherwise")?
                )
            }
            other => {
                return Err(format!(
                    "the expression `{other}` has no MathML form in SBML export"
                ))
            }
        })
    }
}

/// One factor of a UCUM unit as SBML writes it: kind, exponent, scale, multiplier.
type UnitFactor = (&'static str, i32, i32, f64);

/// A UCUM symbol as SBML unit factors, where it is a product of `s`, `min`, `h`, `d`, `L`, `mol`,
/// `g` and `m` with integer exponents and a decimal prefix, over at most one parenthesized
/// group per `/`; `None` otherwise.
fn sbml_unit(symbol: &str) -> Option<Vec<UnitFactor>> {
    if symbol == "1" {
        return Some(vec![("dimensionless", 1, 0, 1.0)]);
    }
    let base = |name: &str| -> Option<(&'static str, f64)> {
        Some(match name {
            "s" => ("second", 1.0),
            "min" => ("second", 60.0),
            "h" => ("second", 3600.0),
            "d" => ("second", 86400.0),
            "L" | "l" => ("litre", 1.0),
            "mol" => ("mole", 1.0),
            "g" => ("gram", 1.0),
            "m" => ("metre", 1.0),
            _ => return None,
        })
    };
    let prefix = |p: char| -> Option<i32> {
        Some(match p {
            'k' => 3,
            'c' => -2,
            'd' => -1,
            'm' => -3,
            'u' => -6,
            'n' => -9,
            'p' => -12,
            'f' => -15,
            _ => return None,
        })
    };
    let mut factors = Vec::new();
    for (k, part) in symbol.split('/').enumerate() {
        let sign = if k == 0 { 1 } else { -1 };
        // One parenthesized group after a `/`, as in `L/(nmol.h)`.
        let part = part
            .strip_prefix('(')
            .and_then(|p| p.strip_suffix(')'))
            .unwrap_or(part);
        if part.contains(['(', ')']) {
            return None;
        }
        for token in part.split('.') {
            if token == "1" {
                continue;
            }
            let digits = token
                .find(|c: char| c == '-' || c.is_ascii_digit())
                .unwrap_or(token.len());
            let (name, exponent) = token.split_at(digits);
            let exponent: i32 = if exponent.is_empty() {
                1
            } else {
                exponent.parse().ok()?
            };
            let (kind, multiplier, scale) = match base(name) {
                Some((kind, multiplier)) => (kind, multiplier, 0),
                None => {
                    let mut chars = name.chars();
                    let scale = prefix(chars.next()?)?;
                    let (kind, multiplier) = base(chars.as_str())?;
                    if multiplier != 1.0 {
                        return None;
                    }
                    (kind, multiplier, scale)
                }
            };
            factors.push((kind, sign * exponent, scale, multiplier));
        }
    }
    Some(factors)
}

/// Every unit written, by UCUM symbol: its unit definition's id, or `None` when it has none.
struct Units {
    definitions: BTreeMap<String, Option<String>>,
    unmapped: BTreeSet<String>,
}

impl Units {
    fn id(&mut self, symbol: &str) -> Option<String> {
        if let Some(found) = self.definitions.get(symbol) {
            return found.clone();
        }
        let id = sbml_unit(symbol).map(|_| {
            let mut id = String::from("unit_");
            for c in symbol.chars() {
                match c {
                    '/' => id.push_str("_per_"),
                    '-' => id.push_str("minus"),
                    c if c.is_ascii_alphanumeric() => id.push(c),
                    _ => id.push('_'),
                }
            }
            id
        });
        if id.is_none() {
            self.unmapped.insert(symbol.to_string());
        }
        self.definitions.insert(symbol.to_string(), id.clone());
        id
    }

    fn attribute(&mut self, unit: Option<&Value>, name: &str) -> String {
        match unit
            .and_then(|u| u.get("symbol"))
            .and_then(Value::as_str)
            .and_then(|symbol| self.id(symbol))
        {
            Some(id) => format!(" {name}=\"{id}\""),
            None => String::new(),
        }
    }

    fn listing(&self) -> String {
        let mut out = String::new();
        for (symbol, id) in &self.definitions {
            let (Some(id), Some(factors)) = (id, sbml_unit(symbol)) else {
                continue;
            };
            let _ = write!(
                out,
                "<unitDefinition id=\"{id}\" name=\"{}\"><listOfUnits>",
                escape(symbol)
            );
            for (kind, exponent, scale, multiplier) in factors {
                let _ = write!(
                    out,
                    "<unit kind=\"{kind}\" exponent=\"{exponent}\" scale=\"{scale}\" \
                     multiplier=\"{multiplier:?}\"/>"
                );
            }
            out.push_str("</listOfUnits></unitDefinition>");
        }
        out
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn non_empty(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(_) => true,
    }
}

fn math_element(inner: String) -> String {
    format!("<math xmlns=\"http://www.w3.org/1998/Math/MathML\">{inner}</math>")
}

/// Writes a package (as its canonical JSON, already loaded against the grammar) as SBML.
pub fn export_sbml(package: &Value, request: &SbmlExportRequest) -> Result<SbmlExport, String> {
    let mut entries: Vec<TranslationEntry> = Vec::new();
    let mut add = |construct: &str, class: TranslationClass, why: String| {
        entries.push(TranslationEntry {
            construct: construct.into(),
            class,
            explanation: why,
        });
    };
    let model = package
        .get("scientific_model")
        .ok_or("the package has no scientific_model")?;
    let known = [
        "id",
        "parameters",
        "random_effects",
        "individual_parameters",
        "components",
        "endpoints",
        "interface",
    ];
    if let Some(object) = model.as_object() {
        for (key, value) in object {
            if !known.contains(&key.as_str()) && non_empty(Some(value)) {
                return Err(format!(
                    "the model declares `{key}`, which SBML export does not write"
                ));
            }
        }
    }
    for key in ["data_bindings", "extensions"] {
        if non_empty(package.get(key)) {
            add(
                key,
                TranslationClass::Lossy,
                format!("the package's `{key}` have no SBML form and are not written"),
            );
        }
    }
    // The model's id names the document, never a symbol math reads: one that is not an `SId` is
    // written with `_` for each other character, and kept as the model's name.
    let model_name = model
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("model")
        .to_string();
    let mut model_id: String = model_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if !model_id.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        model_id.insert(0, '_');
    }
    if model_id != model_name {
        add(
            "model id",
            TranslationClass::EquivalentRewrite,
            format!(
                "the model id `{model_name}` is written as the SId `{model_id}`, its name kept"
            ),
        );
    }
    let components = model
        .get("components")
        .and_then(Value::as_array)
        .ok_or("the model has no components")?;
    let [component] = components.as_slice() else {
        return Err(format!(
            "SBML export writes one component; the model has {}",
            components.len()
        ));
    };
    if component.get("kind").and_then(Value::as_str) != Some("generic_ode") {
        return Err(format!(
            "SBML export writes a `generic_ode` component; this one is `{}` (compose or \
             re-author it as the generic_ode it solves)",
            component.get("kind").and_then(Value::as_str).unwrap_or("?")
        ));
    }
    for key in component.as_object().into_iter().flat_map(|o| o.keys()) {
        if ![
            "kind",
            "id",
            "compartments",
            "derivatives",
            "dosing",
            "initial_state",
            "state_units",
            "reactions",
            "algebraic",
        ]
        .contains(&key.as_str())
            && non_empty(component.get(key))
        {
            return Err(format!(
                "the component declares `{key}`, which SBML export does not write"
            ));
        }
    }
    let random_effects: BTreeSet<String> = model
        .get("random_effects")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|block| {
            block
                .get("effects")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|e| e.as_str().map(str::to_string))
        })
        .collect();
    let writer = Writer {
        random_effects,
        covariates: request.covariates.keys().cloned().collect(),
        read_random_effect: std::cell::Cell::new(false),
        species: std::cell::RefCell::new(BTreeMap::new()),
    };
    let mut units = Units {
        definitions: BTreeMap::new(),
        unmapped: BTreeSet::new(),
    };

    // Time: the unit of the event time the model reads, if it reads one.
    let mut time_units: BTreeSet<String> = BTreeSet::new();
    collect_time_units(model, &mut time_units);
    let time_attribute = match time_units.len() {
        0 => String::new(),
        1 => {
            let symbol = time_units.iter().next().cloned().unwrap_or_default();
            let unit = serde_json::json!({ "symbol": symbol });
            units.attribute(Some(&unit), "timeUnits")
        }
        _ => {
            return Err(format!(
                "the model reads time in several units ({}); SBML has one",
                time_units.into_iter().collect::<Vec<_>>().join(", ")
            ))
        }
    };

    let states: Vec<String> = component
        .get("compartments")
        .and_then(Value::as_array)
        .ok_or("the component has no compartments")?
        .iter()
        .map(|s| {
            s.as_str()
                .map(str::to_string)
                .ok_or("a state id is not a string")
        })
        .collect::<Result<_, _>>()?;
    // SBML has one namespace: a state an output shares its id with is written under a fresh id.
    let output_ids: BTreeSet<String> = model
        .get("interface")
        .and_then(|i| i.get("outputs"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|o| o.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let mut taken: BTreeSet<String> = states.iter().cloned().collect();
    taken.extend(output_ids.iter().cloned());
    let algebraic: &[Value] = component
        .get("algebraic")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice);
    taken.extend(
        algebraic
            .iter()
            .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_string)),
    );
    for collection in ["parameters", "individual_parameters"] {
        taken.extend(
            model
                .get(collection)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|p| p.get("id").and_then(Value::as_str).map(str::to_string)),
        );
    }
    let mut renamed = Vec::new();
    // An algebraic variable is read through the same `state` leaf, so it is renamed the same way.
    let algebraic_ids: Vec<String> = algebraic
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    for state in states.iter().chain(&algebraic_ids) {
        let mut id = state.clone();
        if output_ids.contains(state) {
            id = format!("{state}_state");
            while taken.contains(&id) {
                id.push('_');
            }
            taken.insert(id.clone());
            renamed.push(format!("{state} as {id}"));
        }
        writer.species.borrow_mut().insert(state.clone(), id);
    }
    if !renamed.is_empty() {
        add(
            "species ids",
            TranslationClass::EquivalentRewrite,
            format!(
                "an output shares its id with a state or an algebraic variable, and SBML has one \
                 namespace: they are written {}",
                renamed.join(", ")
            ),
        );
    }
    let species_id = |state: &str| -> String {
        writer
            .species
            .borrow()
            .get(state)
            .cloned()
            .unwrap_or_else(|| state.to_string())
    };
    let derivatives = component
        .get("derivatives")
        .and_then(Value::as_array)
        .ok_or("the component has no derivatives")?;
    let state_units = component.get("state_units");
    let initial_state = component.get("initial_state");

    let mut species = String::new();
    let mut parameters = String::new();
    let mut initial_assignments = String::new();
    let mut rules = String::new();
    let mut reactions_out = String::new();
    let mut domains = 0usize;

    // A state whose derivative is the literal zero and that no declared reaction changes is a
    // constant species: written `constant="false"` with no rule, an algebraic rule beside it
    // would read it as one more undetermined symbol (SBML Test Suite case 00555's `S2`).
    let in_reactions: BTreeSet<&str> = component
        .get("reactions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|r| r.get("stoichiometry").and_then(Value::as_object))
        .flat_map(|s| s.keys().map(String::as_str))
        .collect();
    let held: BTreeSet<&str> = states
        .iter()
        .zip(derivatives)
        .filter(|(state, derivative)| {
            derivative.get("op").and_then(Value::as_str) == Some("constant")
                && derivative.get("value").and_then(Value::as_f64) == Some(0.0)
                && !in_reactions.contains(state.as_str())
        })
        .map(|(state, _)| state.as_str())
        .collect();

    for state in &states {
        let unit = units.attribute(state_units.and_then(|u| u.get(state)), "substanceUnits");
        let source = initial_state.and_then(|s| s.get(state));
        let initial = match source.and_then(|s| s.get("source")).and_then(Value::as_str) {
            None => " initialAmount=\"0\"".to_string(),
            Some("literal") => format!(
                " initialAmount=\"{:?}\"",
                source
                    .and_then(|s| s.get("value"))
                    .and_then(Value::as_f64)
                    .ok_or("a literal initial state without a value")?
            ),
            Some("individual") => {
                let id = source
                    .and_then(|s| s.get("id"))
                    .and_then(Value::as_str)
                    .ok_or("an initial state without an id")?;
                let _ = write!(
                    initial_assignments,
                    "<initialAssignment symbol=\"{}\">{}</initialAssignment>",
                    sid(&species_id(state))?,
                    math_element(format!("<ci>{}</ci>", sid(id)?))
                );
                String::new()
            }
            Some(other) => {
                return Err(format!(
                    "the initial state of `{state}` is `{other}`, which SBML export does not write"
                ))
            }
        };
        let _ = write!(
            species,
            "<species id=\"{}\" compartment=\"{EXPORT_COMPARTMENT}\"{initial}{unit} \
             hasOnlySubstanceUnits=\"true\" boundaryCondition=\"false\" constant=\"{}\"/>",
            sid(&species_id(state))?,
            held.contains(state.as_str())
        );
    }

    for parameter in model
        .get("parameters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = parameter.get("id").and_then(Value::as_str).unwrap_or("");
        if parameter.get("role").and_then(Value::as_str) == Some("residual") {
            continue;
        }
        if parameter
            .get("domain")
            .and_then(Value::as_str)
            .is_some_and(|d| d != "real")
            || parameter.get("domain").is_some_and(Value::is_object)
        {
            domains += 1;
        }
        let value = parameter
            .get("value")
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("parameter `{id}` has no value"))?;
        let unit = units.attribute(parameter.get("unit"), "units");
        let _ = write!(
            parameters,
            "<parameter id=\"{}\" value=\"{value:?}\"{unit} constant=\"true\"/>",
            sid(id)?
        );
    }
    for individual in model
        .get("individual_parameters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = individual.get("id").and_then(Value::as_str).unwrap_or("");
        for key in individual.as_object().into_iter().flat_map(|o| o.keys()) {
            if !["id", "unit", "expression"].contains(&key.as_str()) {
                return Err(format!(
                    "individual parameter `{id}` declares `{key}`, which SBML export does not \
                     write"
                ));
            }
        }
        let unit = units.attribute(individual.get("unit"), "units");
        let expression = writer
            .math(individual.get("expression").ok_or("no expression")?)
            .map_err(|e| format!("individual parameter `{id}`: {e}"))?;
        let _ = write!(
            parameters,
            "<parameter id=\"{}\"{unit} constant=\"true\"/>",
            sid(id)?
        );
        let _ = write!(
            initial_assignments,
            "<initialAssignment symbol=\"{id}\">{}</initialAssignment>",
            math_element(expression)
        );
    }

    let declared: BTreeSet<String> = model
        .get("parameters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(
            model
                .get("individual_parameters")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        )
        .filter_map(|p| p.get("id").and_then(Value::as_str).map(str::to_string))
        .chain(writer.species.borrow().values().cloned())
        .chain(states.iter().cloned())
        .collect();
    for (id, value) in &request.covariates {
        if declared.contains(id) {
            return Err(format!(
                "the covariate `{id}` shares its id with a parameter or state, and SBML has one \
                 namespace"
            ));
        }
        let _ = write!(
            parameters,
            "<parameter id=\"{}\" value=\"{}\" constant=\"true\"/>",
            sid(id)?,
            number(*value)?
                .trim_start_matches("<cn>")
                .trim_end_matches("</cn>")
        );
    }
    if !request.covariates.is_empty() {
        add(
            "covariates",
            TranslationClass::EquivalentRewrite,
            format!(
                "the covariates {} are constant parameters at the values the caller gave, which \
                 it sets per experiment",
                request
                    .covariates
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    let interface = model.get("interface");
    if non_empty(interface.and_then(|i| i.get("inputs"))) {
        return Err("the model declares input ports, which SBML export does not write".into());
    }
    for output in interface
        .and_then(|i| i.get("outputs"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = output.get("id").and_then(Value::as_str).unwrap_or("");
        let expression = writer
            .math(
                output
                    .get("expression")
                    .ok_or("an output without an expression")?,
            )
            .map_err(|e| format!("output `{id}`: {e}"))?;
        // An output declares no unit of its own; the endpoints that observe it declare theirs, and
        // where they agree that is the output's unit.
        let observed: Vec<&Value> = model
            .get("endpoints")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|e| e.pointer("/prediction/output/id").and_then(Value::as_str) == Some(id))
            .filter_map(|e| e.get("unit"))
            .collect();
        let agreed = observed
            .first()
            .copied()
            .filter(|first| observed.iter().all(|u| u == first));
        let declared = output.get("unit").or(agreed);
        let unit = units.attribute(declared, "units");
        let _ = write!(
            parameters,
            "<parameter id=\"{}\"{unit} constant=\"false\"/>",
            sid(id)?
        );
        let _ = write!(
            rules,
            "<assignmentRule variable=\"{id}\">{}</assignmentRule>",
            math_element(expression)
        );
    }

    // Issue #22: an algebraic variable is a non-constant parameter that only its algebraic rule
    // determines, the form the import reads back as one; its Newton guess is the value.
    for variable in algebraic {
        let id = variable
            .get("id")
            .and_then(Value::as_str)
            .ok_or("an algebraic variable without an id")?;
        let constraint = writer
            .math(
                variable
                    .get("constraint")
                    .ok_or_else(|| format!("the algebraic variable `{id}` has no constraint"))?,
            )
            .map_err(|e| format!("algebraic variable `{id}`: {e}"))?;
        let unit = units.attribute(variable.get("unit"), "units");
        let value = variable
            .get("guess")
            .and_then(Value::as_f64)
            .map_or(String::new(), |guess| format!(" value=\"{guess:?}\""));
        let _ = write!(
            parameters,
            "<parameter id=\"{}\"{value}{unit} constant=\"false\"/>",
            sid(&species_id(id))?
        );
        let _ = write!(
            rules,
            "<algebraicRule>{}</algebraicRule>",
            math_element(constraint)
        );
    }
    if !algebraic.is_empty() {
        add(
            "algebraic",
            TranslationClass::Exact,
            "each algebraic variable is a non-constant parameter determined by its algebraic \
             rule, its guess the parameter's value"
                .into(),
        );
    }

    let declared: Vec<Reaction> = match component.get("reactions") {
        Some(reactions) if non_empty(Some(reactions)) => serde_json::from_value(reactions.clone())
            .map_err(|e| format!("the reactions do not read: {e}"))?,
        _ => Vec::new(),
    };
    if declared.is_empty() {
        for (state, derivative) in states.iter().zip(derivatives) {
            if held.contains(state.as_str()) {
                // A constant species takes no rule.
                continue;
            }
            let rate = writer
                .math(derivative)
                .map_err(|e| format!("d({state})/dt: {e}"))?;
            let _ = write!(
                rules,
                "<rateRule variable=\"{}\">{}</rateRule>",
                species_id(state),
                math_element(rate)
            );
        }
        add(
            "derivatives",
            TranslationClass::Exact,
            "each state's derivative is a rate rule on its species, in amount per time".into(),
        );
    } else {
        for reaction in &declared {
            let flux = serde_json::to_value(reaction_flux(reaction)).map_err(|e| e.to_string())?;
            let law = writer
                .math(&flux)
                .map_err(|e| format!("reaction `{}`: {e}", reaction.id.0))?;
            let side = |sign: f64| -> Result<String, String> {
                let mut out = String::new();
                for (species, n) in &reaction.stoichiometry {
                    if n * sign > 0.0 {
                        let _ = write!(
                            out,
                            "<speciesReference species=\"{}\" stoichiometry=\"{:?}\" \
                             constant=\"true\"/>",
                            sid(&species_id(species.0.as_str()))?,
                            n.abs()
                        );
                    }
                }
                Ok(out)
            };
            let (reactants, products) = (side(-1.0)?, side(1.0)?);
            let _ = write!(
                reactions_out,
                "<reaction id=\"{}\" reversible=\"true\">",
                sid(reaction.id.0.as_str())?
            );
            if !reactants.is_empty() {
                let _ = write!(
                    reactions_out,
                    "<listOfReactants>{reactants}</listOfReactants>"
                );
            }
            if !products.is_empty() {
                let _ = write!(reactions_out, "<listOfProducts>{products}</listOfProducts>");
            }
            let _ = write!(
                reactions_out,
                "<kineticLaw>{}</kineticLaw></reaction>",
                math_element(law)
            );
        }
        add(
            "reactions",
            TranslationClass::Exact,
            format!(
                "{} declared reactions, each kinetic law the reaction's flux in amount per time; \
                 the derivatives are proved equal to N v, so they are not written apart",
                declared.len()
            ),
        );
    }

    if non_empty(model.get("endpoints")) {
        add(
            "endpoints",
            TranslationClass::Lossy,
            "SBML has no observation model: endpoints, their likelihoods and residual parameters \
             are not written (the outputs are, as assignment rules)"
                .into(),
        );
    }
    add(
        "dosing",
        TranslationClass::Lossy,
        "SBML has no dosing declaration: the component's dosing is not written".into(),
    );
    if !writer.random_effects.is_empty() {
        add(
            "random effects",
            TranslationClass::Lossy,
            format!(
                "SBML has no random effects: {} are not written{}",
                writer.random_effects.len(),
                if writer.read_random_effect.get() {
                    ", and each is read at zero, its mean"
                } else {
                    ""
                }
            ),
        );
    }
    if domains > 0 {
        add(
            "parameter domains",
            TranslationClass::Lossy,
            format!("SBML has no parameter domains: {domains} domains are not written"),
        );
    }
    if !units.unmapped.is_empty() {
        add(
            "units",
            TranslationClass::Lossy,
            format!(
                "no unit definition is written for {}: the declarations using them carry none",
                units
                    .unmapped
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    let lossy: Vec<&TranslationEntry> = entries
        .iter()
        .filter(|e| matches!(e.class, TranslationClass::Lossy))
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

    let mut document = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml \
         xmlns=\"http://www.sbml.org/sbml/level3/version2/core\" level=\"3\" version=\"2\">\n",
    );
    let _ = writeln!(
        document,
        "<model id=\"{model_id}\" name=\"{}\"{time_attribute}>",
        escape(&model_name)
    );
    let definitions = units.listing();
    if !definitions.is_empty() {
        let _ = writeln!(
            document,
            "<listOfUnitDefinitions>{definitions}</listOfUnitDefinitions>"
        );
    }
    let _ = writeln!(
        document,
        "<listOfCompartments><compartment id=\"{EXPORT_COMPARTMENT}\" spatialDimensions=\"3\" \
         size=\"1\" units=\"dimensionless\" constant=\"true\"/></listOfCompartments>"
    );
    for (list, body) in [
        ("listOfSpecies", species),
        ("listOfParameters", parameters),
        ("listOfInitialAssignments", initial_assignments),
        ("listOfRules", rules),
        ("listOfReactions", reactions_out),
    ] {
        if !body.is_empty() {
            let _ = writeln!(document, "<{list}>{body}</{list}>");
        }
    }
    document.push_str("</model>\n</sbml>\n");

    let source = serde_json::to_vec(package).map_err(|e| e.to_string())?;
    Ok(SbmlExport {
        certificate: TranslationCertificate {
            adapter: SBML_EXPORT_ADAPTER.into(),
            adapter_version: env!("CARGO_PKG_VERSION").into(),
            source_hash: format!("sha256:{:x}", Sha256::digest(&source)),
            destination_hash: Some(format!("sha256:{:x}", Sha256::digest(document.as_bytes()))),
            entries,
            lossy_approved: request.allow_lossy,
        },
        document,
        species: states
            .iter()
            .map(|state| (state.clone(), species_id(state)))
            .collect(),
    })
}

fn collect_time_units(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("time") {
                if let Some(symbol) = map
                    .get("unit")
                    .and_then(|u| u.get("symbol"))
                    .and_then(Value::as_str)
                {
                    out.insert(symbol.to_string());
                }
            }
            map.values().for_each(|v| collect_time_units(v, out));
        }
        Value::Array(items) => items.iter().for_each(|v| collect_time_units(v, out)),
        _ => {}
    }
}
