//! The structural component: a closed form by its slots, or differential equations written out.

use std::collections::BTreeMap;

use mantra_authoring::grammar_text;
use serde_json::{json, Value};

use super::sections::STATES_ELSEWHERE;
use super::{derivative_of, placeholder, push_value, Assembler, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::rows::{self, Owner};
use crate::syntax::{is_dose_row, is_state_row, pieces, trim, Row};
use crate::vocabulary::{nearest, normal, phrase};

/// The grammar type the rows of differential equations are fields of.
const EQUATIONS: Owner = Owner {
    definition: "StructuralComponent",
    variant: Some("generic_ode"),
};

/// Differential equations as their rows are read.
struct Equations {
    component: Value,
    /// The states in the order declared, which is the order of the derivatives.
    states: Vec<(String, Range)>,
    /// Each state's right-hand side with its place and its row's key.
    derivatives: BTreeMap<String, Derivative>,
}

/// The right-hand side of one `d(A)/dt` row.
struct Derivative {
    expression: Value,
    /// Where the expression is.
    range: Range,
    /// Where `d(A)/dt` is.
    key: Range,
}

impl<'d> Assembler<'d> {
    /// The value of a component's `Type` row.
    pub(super) fn type_row(&self, section: &Section<'d>) -> Option<Range> {
        section
            .rows
            .iter()
            .find(|row| normal(row.key.text(self.clean)) == "type")
            .and_then(|row| row.value)
    }

    /// The kind a component states, where it is one.
    pub(super) fn kind_of(&self, section: &Section<'d>) -> Option<String> {
        let typed = normal(self.type_row(section)?.text(self.clean));
        grammar_text::variants("StructuralComponent")
            .into_iter()
            .find(|kind| normal(kind) == typed)
    }

    /// The kind a `Component` section states, reported where it states none.
    pub(super) fn component_kind(&mut self, section: &Section<'d>) -> Option<String> {
        let kind = self.kind_of(section);
        if kind.is_none() {
            let kinds: Vec<String> = grammar_text::variants("StructuralComponent")
                .iter()
                .map(|k| phrase(k))
                .collect();
            let list = kinds.join(", ");
            match self.type_row(section) {
                None => self.error(
                    "missing_field",
                    section.line.range,
                    format!("a component needs a `Type`: {list}"),
                ),
                Some(range) => {
                    let typed = range.text(self.clean);
                    let mut diagnostic = Diagnostic::error(
                        "unknown_word",
                        range,
                        format!("`{typed}` is no component type; the types are {list}"),
                    );
                    for near in nearest(typed, kinds.iter().map(String::as_str)) {
                        diagnostic = diagnostic.suggest(range, near);
                    }
                    self.report(diagnostic);
                }
            }
        }
        kind
    }

    /// `Initial A, B = R0_i` into `initial_state`; whether the row was one.
    pub(super) fn initial_row(
        &mut self,
        row: &Row,
        value: Range,
        path: &str,
        component: &mut Value,
    ) -> bool {
        let words = pieces(self.clean, row.key);
        if words.len() < 2 || normal(words[0].text(self.clean)) != "initial" {
            return false;
        }
        let states = self.names(Range::new(words[1].start, row.key.end));
        let text = value.text(self.clean);
        let inside = text
            .strip_prefix("individual(")
            .and_then(|t| t.strip_suffix(')'));
        let source = if text.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.') {
            let Some(x) = self.number(value) else {
                return true;
            };
            json!({"source": "literal", "value": x})
        } else {
            match rows::name(inside.unwrap_or(text).trim()) {
                Ok(id) => json!({"source": "individual", "id": id}),
                Err(_) => {
                    self.error(
                        "initial",
                        value,
                        "a state starts at a number or at an individual parameter; give an \
                         expression a name under `Individual parameters`",
                    );
                    return true;
                }
            }
        };
        for (state, range) in states {
            if component["initial_state"].get(&state).is_some() {
                self.error(
                    "duplicate_field",
                    range,
                    format!("`{state}` starts at two values"),
                );
            }
            self.place(
                format!("{path}.initial_state.{state}"),
                value,
                Some("Initial"),
            );
            component["initial_state"][&state] = source.clone();
        }
        true
    }

    /// A closed-form component of a known kind.
    pub(super) fn component(&mut self, section: &Section<'d>, kind: &str) -> Value {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.components[id={id}]");
        self.place(&path, section.line.range, None);
        let owner = Owner {
            definition: "StructuralComponent",
            variant: Some(kind),
        };
        let mut component = json!({"kind": kind, "id": id});
        let mut rest = Vec::new();
        for row in &section.rows {
            let (Some(value), None) = (row.value, &row.problem) else {
                if row.problem.is_none() {
                    self.error("not_a_row", row.range, STATES_ELSEWHERE);
                }
                continue;
            };
            if normal(row.key.text(self.clean)) != "type"
                && !self.initial_row(row, value, &path, &mut component)
            {
                rest.push(*row);
            }
        }
        self.spelled_rows(&owner.table(), owner, &rest, &path, &mut component);
        let given = section.keys(self.clean);
        self.required(
            owner,
            &format!("a {}", phrase(kind)),
            section.line.range,
            &component,
            &given,
        );
        component
    }

    /// Differential equations: the states, each one's equation, where a dose goes, and the rows
    /// any `generic_ode` takes.
    pub(super) fn equations(&mut self, section: &Section<'d>) -> Value {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.components[id={id}]");
        self.place(&path, section.line.range, None);
        let mut read = Equations {
            component: json!({"kind": "generic_ode", "id": id}),
            states: Vec::new(),
            derivatives: BTreeMap::new(),
        };
        for row in &section.rows {
            let key = row.key.text(self.clean);
            match row.value {
                None if is_state_row(key) => self.states(row, &path, &mut read),
                None if is_dose_row(key) => self.dose_into(row, &path, &mut read.component),
                None => {}
                Some(value) => {
                    if let Some(state) = derivative_of(key) {
                        self.derivative(row, state, value, &mut read);
                    } else if row.problem.is_none()
                        && normal(key) != "type"
                        && !self.initial_row(row, value, &path, &mut read.component)
                    {
                        let table = EQUATIONS.table();
                        self.spelled_rows(&table, EQUATIONS, &[*row], &path, &mut read.component);
                    }
                }
            }
        }
        self.order_derivatives(&path, &mut read);
        self.complete(section, &read);
        read.component
    }

    /// `State A, B [mg]`.
    fn states(&mut self, row: &Row, path: &str, read: &mut Equations) {
        let (names, unit) = self.state_row(row);
        // The first pass has reported names that cannot be read.
        let readable = match rows::names(names.text(self.clean)) {
            Ok(_) => self.names(names),
            Err(_) => Vec::new(),
        };
        for (state, range) in readable {
            if read.states.iter().any(|(s, _)| *s == state) {
                continue;
            }
            if let Some(unit) = unit {
                read.component["state_units"][&state] = json!({"symbol": unit.text(self.clean)});
                self.place(format!("{path}.state_units.{state}"), unit, None);
            }
            let at = format!("{path}.compartments[{}]", read.states.len());
            self.place(at, range, None);
            read.states.push((state, range));
        }
    }

    /// `Dose into A`.
    fn dose_into(&mut self, row: &Row, path: &str, component: &mut Value) {
        let words = pieces(self.clean, row.key);
        let range = Range::new(words[2].start, row.key.end);
        if component.get("dosing").is_some() {
            self.error("duplicate_field", row.key, "the dosing is given twice");
        } else if let Some(state) = self.name(range) {
            self.place(format!("{path}.dosing"), range, Some("Dose into"));
            component["dosing"] = json!({"mode": "direct", "dose_compartment": state});
        }
    }

    /// `d(A)/dt = expression`, whose key names `state`.
    fn derivative(&mut self, row: &Row, state: &str, value: Range, read: &mut Equations) {
        let key = row.key.text(self.clean);
        let start = row.key.start + key.find('(').map_or(0, |i| i + 1);
        let range = trim(self.clean, Range::new(start, start + state.len()));
        let Some(state) = self.name(range) else {
            return;
        };
        let expression = if row.problem.is_none() {
            self.expression(value)
        } else {
            placeholder()
        };
        if let Some(first) = read.derivatives.get(&state) {
            let diagnostic = Diagnostic::error(
                "duplicate_derivative",
                row.key,
                format!("`d({state})/dt` is given twice"),
            );
            self.report(diagnostic.related(first.key, "first given here"));
            return;
        }
        let derivative = Derivative {
            expression,
            range: value,
            key: row.key,
        };
        read.derivatives.insert(state, derivative);
    }

    /// Puts the equations in the order of the states, reporting a state with none and an equation
    /// of no state.
    fn order_derivatives(&mut self, path: &str, read: &mut Equations) {
        for (i, (state, range)) in read.states.iter().enumerate() {
            let expression = match read.derivatives.remove(state) {
                Some(derivative) => {
                    let at = format!("{path}.derivatives[{i}]");
                    self.place(at, derivative.range, None);
                    derivative.expression
                }
                None => {
                    self.error(
                        "missing_derivative",
                        *range,
                        format!("`{state}` has no equation: write `d({state})/dt = ...`"),
                    );
                    placeholder()
                }
            };
            push_value(&mut read.component, "derivatives", expression);
        }
        for (state, derivative) in &read.derivatives {
            let mut diagnostic = Diagnostic::error(
                "undeclared_name",
                derivative.key,
                format!("`{state}` is not declared as a state; add it to `State`"),
            );
            for near in nearest(state, read.states.iter().map(|(s, _)| s.as_str())) {
                diagnostic = diagnostic.suggest(derivative.key, format!("d({near})/dt"));
            }
            self.report(diagnostic);
        }
        let states: Vec<&String> = read.states.iter().map(|(s, _)| s).collect();
        read.component["compartments"] = json!(states);
        if read.component.get("derivatives").is_none() {
            read.component["derivatives"] = json!([]);
        }
    }

    /// Asks for the two things differential equations cannot go without.
    fn complete(&mut self, section: &Section<'d>, read: &Equations) {
        if read.states.is_empty() {
            self.error(
                "missing_field",
                section.line.range,
                "declare the states: `State A, B`",
            );
        }
        let has_dosing = read.component.get("dosing").is_some();
        if !has_dosing && !section.keys(self.clean).contains(&"dosing".into()) {
            self.error(
                "missing_field",
                section.line.range,
                "say where a dose goes: `Dose into A`, or a `Dosing` row",
            );
        }
    }
}
