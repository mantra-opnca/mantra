//! `Observe` sections: what is measured, in which unit, and how it varies about its prediction.

use mantra_authoring::grammar_text;
use serde_json::{json, Map, Value};

use super::{has_id, push, Assembler, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::forms;
use crate::rows::Owner;
use crate::spellings;
use crate::syntax::Row;
use crate::vocabulary::{nearest, normal, phrase};

/// The grammar type an endpoint's own rows are fields of.
const ENDPOINT: Owner = Owner {
    definition: "Endpoint",
    variant: None,
};

impl<'d> Assembler<'d> {
    /// One `Observe NAME from COMPONENT` section.
    pub(super) fn observe(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let id = section.id.clone().unwrap_or_default();
        if has_id(&model["endpoints"], &id) {
            return;
        }
        let path = format!("scientific_model.endpoints[id={id}]");
        self.place(&path, section.line.range, None);
        let mut endpoint = json!({ "id": id });
        if let Some(from) = section.line.from {
            self.place(format!("{path}.component"), from, Some("Observe"));
            if let Some(component) = self.name(from) {
                endpoint["component"] = json!(component);
            }
        }
        let kind = self.likelihood(section, &path, &mut endpoint);
        let law_rows = self.endpoint_rows(section, &path, &mut endpoint);
        if let Some(kind) = &kind {
            self.law_rows(section, kind, &law_rows, &path, &mut endpoint);
        } else if endpoint.get("likelihood").is_some() {
            // The law was written whole in its row, so no other row belongs to it.
            for row in law_rows {
                self.unknown_row(row.key, &["Prediction", "Unit", "Likelihood"]);
            }
        }
        let given = section.keys(self.clean);
        if endpoint.get("prediction").is_none() && !given.contains(&"prediction".into()) {
            self.error(
                "missing_field",
                section.line.range,
                "say what is measured: `Prediction = central concentration` or `output(NAME)`",
            );
        }
        push(model, "endpoints", endpoint);
    }

    /// The `Likelihood` row: a kind whose fields the other rows give, which is returned, or a
    /// whole law in one phrase, which goes into `endpoint` as it is.
    fn likelihood(
        &mut self,
        section: &Section<'d>,
        path: &str,
        endpoint: &mut Value,
    ) -> Option<String> {
        let Some(row) = section.row(self.clean, "likelihood") else {
            self.error(
                "missing_field",
                section.line.range,
                "say how the measurement varies about its prediction: a `Likelihood` row",
            );
            return None;
        };
        let (Some(value), None) = (row.value, &row.problem) else {
            return None;
        };
        let text = value.text(self.clean);
        self.place(format!("{path}.likelihood"), value, Some("Likelihood"));
        let kinds = grammar_text::variants("ObservationLikelihood");
        if let Some(kind) = kinds.iter().find(|k| normal(k) == normal(text)) {
            endpoint["likelihood"] = json!({ "kind": kind });
            return Some(kind.clone());
        }
        if text.contains('(') {
            let law = spellings::table("Law");
            let read = forms::read_phrase(law, self.clean, value, &self.names)
                .or_else(|_| grammar_text::parse_value("ObservationLikelihood", text, &self.names));
            match read {
                Ok(likelihood) => endpoint["likelihood"] = likelihood,
                Err(error) => self.unreadable(value, error),
            }
            return None;
        }
        let phrases: Vec<String> = kinds.iter().map(|k| phrase(k)).collect();
        let mut diagnostic = Diagnostic::error(
            "unknown_word",
            value,
            format!(
                "`{text}` is no likelihood; the likelihoods are {}",
                phrases.join(", ")
            ),
        );
        for near in nearest(text, phrases.iter().map(String::as_str)) {
            diagnostic = diagnostic.suggest(value, near);
        }
        self.report(diagnostic);
        None
    }

    /// Reads `Prediction` and `Unit`, and returns the rows left for the likelihood.
    fn endpoint_rows(
        &mut self,
        section: &Section<'d>,
        path: &str,
        endpoint: &mut Value,
    ) -> Vec<&'d Row> {
        let likelihood = section.row(self.clean, "likelihood").map(|row| row.range);
        let mut rest = Vec::new();
        for row in &section.rows {
            let key = normal(row.key.text(self.clean));
            match (key.as_str(), row.value) {
                _ if row.problem.is_some() => {}
                ("likelihood", Some(_)) => {
                    if Some(row.range) != likelihood {
                        self.error("duplicate_field", row.key, "`Likelihood` is given twice");
                    }
                }
                ("unit" | "prediction", Some(value)) => {
                    self.field_row(ENDPOINT, row, value, path, endpoint);
                }
                _ => rest.push(*row),
            }
        }
        rest
    }

    /// Reads the fields of a likelihood of a known kind, and asks for those it lacks.
    fn law_rows(
        &mut self,
        section: &Section<'d>,
        kind: &str,
        rows: &[&Row],
        path: &str,
        endpoint: &mut Value,
    ) {
        let law = Owner {
            definition: "ObservationLikelihood",
            variant: Some(kind),
        };
        let table = law.table();
        let at = format!("{path}.likelihood");
        let mut likelihood = endpoint["likelihood"].take();
        self.spelled_rows(&table, law, rows, &at, &mut likelihood);
        let likelihood = spellings::packed(&table, likelihood).unwrap_or_default();
        let place: Range = section
            .row(self.clean, "likelihood")
            .and_then(|row| row.value)
            .unwrap_or(section.line.range);
        let what = format!("a {} likelihood", phrase(kind));
        self.required(law, &what, place, &likelihood, &section.keys(self.clean));
        endpoint["likelihood"] = likelihood;
    }
}
