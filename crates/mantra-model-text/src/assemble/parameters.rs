//! Parameters, individual parameters, and the inputs, outputs and covariates around them.

use serde_json::{json, Map, Value};

use super::{has_id, placeholder, push, push_value, split_unit, Assembler, Section};
use crate::diagnostic::Range;
use crate::rows::{self, Owner};
use crate::syntax::{pieces, trim, unit_end};
use crate::vocabulary::normal;

/// `positive`, `between 0 and 1`, ... as the grammar's domain.
fn domain(text: &str) -> Option<Value> {
    let words: Vec<String> = text.split_whitespace().map(str::to_lowercase).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let x = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite());
    Some(match words.as_slice() {
        [word @ ("positive" | "nonnegative" | "real")] => json!(word),
        ["between", lower, "and", upper] => {
            json!({"bounded": {"lower": x(lower)?, "upper": x(upper)?}})
        }
        ["greater", "than", lower] => json!({"greater_than": {"lower": x(lower)?}}),
        ["less", "than", upper] => json!({"less_than": {"upper": x(upper)?}}),
        _ => return None,
    })
}

/// The domains as a message lists them.
const DOMAINS: &str = "`positive`, `nonnegative`, `real`, `between 0 and 1`, `greater than 0` or \
                       `less than 1`";

impl<'d> Assembler<'d> {
    /// `NAME = value [unit] domain` rows, every parameter with the role its heading gives.
    pub(super) fn parameters(
        &mut self,
        section: &Section<'d>,
        role: &str,
        model: &mut Map<String, Value>,
    ) {
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            if has_id(&model["parameters"], &id) {
                continue;
            }
            let path = format!("scientific_model.parameters[id={id}]");
            self.place(&path, row.range, None);
            let mut parameter = json!({"id": id, "value": 1.0, "unit": {"symbol": "1"}, "domain": "real", "role": role});
            if let (Some(value), None) = (row.value, &row.problem) {
                self.parameter(value, row.range, &path, &mut parameter);
            }
            push(model, "parameters", parameter);
        }
    }

    /// One parameter's value, unit and domain.
    pub(super) fn parameter(
        &mut self,
        value: Range,
        row: Range,
        path: &str,
        parameter: &mut Value,
    ) {
        let text = value.text(self.clean);
        let open = text.find('[').map(|i| value.start + i);
        let close = open
            .and_then(|open| unit_end(self.clean, open))
            .filter(|end| *end <= value.end);
        let (Some(open), Some(close)) = (open, close) else {
            self.error(
                "missing_unit",
                value,
                "a parameter is written `NAME = value [unit] domain`; a parameter with no unit is \
                 `[1]`",
            );
            return;
        };
        let number = trim(self.clean, Range::new(value.start, open));
        if number.start == number.end {
            self.error(
                "missing_value",
                row,
                "a starting value goes before the unit",
            );
        } else if let Some(x) = self.number(number) {
            parameter["value"] = json!(x);
        }
        self.place(format!("{path}.value"), number, None);
        let unit = Range::new(open + 1, close - 1);
        parameter["unit"]["symbol"] = json!(unit.text(self.clean));
        self.place(format!("{path}.unit"), unit, None);
        let words = trim(self.clean, Range::new(close, value.end));
        self.place(format!("{path}.domain"), words, None);
        if words.start == words.end {
            let id = parameter["id"].as_str().unwrap_or_default().to_string();
            self.error(
                "missing_domain",
                Range::new(open, close),
                format!("say which values `{id}` may take, after the unit: {DOMAINS}"),
            );
        } else if let Some(domain) = domain(words.text(self.clean)) {
            parameter["domain"] = domain;
        } else {
            self.error(
                "unknown_domain",
                words,
                format!(
                    "`{}` is not a domain; write {DOMAINS}",
                    words.text(self.clean)
                ),
            );
        }
    }

    /// `CL_i = CL * exp(ETA_CL) [L/h]` rows.
    pub(super) fn individuals(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            if has_id(&model["individual_parameters"], &id) {
                continue;
            }
            let path = format!("scientific_model.individual_parameters[id={id}]");
            self.place(&path, row.range, None);
            let mut parameter =
                json!({"id": id, "unit": {"symbol": "1"}, "expression": placeholder()});
            if let (Some(value), None) = (row.value, &row.problem) {
                let (expression, unit) = split_unit(self.clean, value);
                self.place(format!("{path}.expression"), expression, None);
                parameter["expression"] = self.expression(expression);
                match unit {
                    Some(unit) => {
                        self.place(format!("{path}.unit"), unit, None);
                        parameter["unit"]["symbol"] = json!(unit.text(self.clean));
                    }
                    None => self.error(
                        "missing_unit",
                        value,
                        format!("end the row with the unit of `{id}`, such as [L/h], or [1]"),
                    ),
                }
            }
            push(model, "individual_parameters", parameter);
        }
    }

    /// `NAME = covariate(X) [unit]` rows.
    pub(super) fn inputs(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let mut inputs = Vec::new();
        for row in &section.rows {
            let (Ok(id), Some(value), None) = (
                rows::name(row.key.text(self.clean)),
                row.value,
                &row.problem,
            ) else {
                continue;
            };
            self.place(
                format!("scientific_model.interface.inputs[id={id}]"),
                row.range,
                None,
            );
            match (self.input_covariate(row), split_unit(self.clean, value).1) {
                (Some((covariate, _)), Some(unit)) => inputs.push(
                    json!({"id": id, "covariate": covariate, "unit": {"symbol": unit.text(self.clean)}}),
                ),
                _ => self.error(
                    "input",
                    value,
                    "an input is a covariate with its unit: `covariate(CP) [mg/L]`",
                ),
            }
        }
        extend_interface(model, "inputs", inputs);
    }

    /// `NAME = expression [unit]` rows; an output may leave its unit unstated.
    pub(super) fn outputs(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let mut outputs = Vec::new();
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            let path = format!("scientific_model.interface.outputs[id={id}]");
            self.place(&path, row.range, None);
            let mut output = json!({"id": id, "expression": placeholder()});
            if let (Some(value), None) = (row.value, &row.problem) {
                let (expression, unit) = split_unit(self.clean, value);
                self.place(format!("{path}.expression"), expression, None);
                output["expression"] = self.expression(expression);
                if let Some(unit) = unit {
                    output["unit"] = json!({"symbol": unit.text(self.clean)});
                    self.place(format!("{path}.unit"), unit, None);
                }
            }
            outputs.push(output);
        }
        extend_interface(model, "outputs", outputs);
    }

    /// `NAME imputation = RULE` rows.
    pub(super) fn covariates(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let owner = Owner {
            definition: "CovariateDeclaration",
            variant: None,
        };
        let field = owner
            .fields()
            .into_iter()
            .find(|f| f.name == "imputation")
            .expect("the grammar has the field");
        for row in &section.rows {
            let words = pieces(self.clean, row.key);
            let (Some(value), None) = (row.value, &row.problem) else {
                continue;
            };
            let [name, what] = words.as_slice() else {
                self.error(
                    "covariate",
                    row.key,
                    "a row here is `NAME imputation = step forward`",
                );
                continue;
            };
            if normal(what.text(self.clean)) != "imputation" {
                self.unknown_row(*what, &["imputation"]);
                continue;
            }
            let Some(id) = self.name(*name) else { continue };
            if has_id(model.get("covariates").unwrap_or(&Value::Null), &id) {
                self.error(
                    "duplicate_field",
                    row.key,
                    format!("`{id}` has an imputation already"),
                );
                continue;
            }
            if !self.is_declared("covariate", &id) {
                self.declare("covariate", &id, *name);
            }
            self.place(
                format!("scientific_model.covariates[id={id}]"),
                row.range,
                None,
            );
            match owner.read(&field, value.text(self.clean), &self.names) {
                Ok(imputation) => push(
                    model,
                    "covariates",
                    json!({"id": id, "imputation": imputation}),
                ),
                Err(error) => self.unreadable(value, error),
            }
        }
    }
}

/// Adds ports; an empty heading still declares the interface.
fn extend_interface(model: &mut Map<String, Value>, key: &str, ports: Vec<Value>) {
    let interface = model.entry("interface").or_insert_with(|| json!({}));
    for port in ports {
        push_value(interface, key, port);
    }
}
