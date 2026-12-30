//! The last check of what was read: each declaration against the grammar's own type.

use mantra_model::ScientificModel;
use serde_json::{json, Map, Value};

use super::Assembler;
use crate::diagnostic::{Range, Severity};
use crate::spellings;
use crate::vocabulary::DECLARATIONS;

impl<'d> Assembler<'d> {
    /// Holds every declaration to its grammar type, so a refusal is placed at the declaration.
    pub(super) fn typed(&mut self, model: &Map<String, Value>) {
        let failed = |d: &crate::Diagnostic| d.severity == Severity::Error;
        if self.diagnostics.iter().any(failed) {
            return;
        }
        for (key, value) in model {
            let items: Vec<(Value, String)> = match value.as_array() {
                Some(items) => items
                    .iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default();
                        (json!([item]), format!("scientific_model.{key}[id={id}]"))
                    })
                    .collect(),
                None => vec![(value.clone(), format!("scientific_model.{key}"))],
            };
            for (item, path) in items {
                if let Err(message) = read_alone(key, item) {
                    self.refused(key, &path, message);
                }
            }
        }
    }

    /// Reports the grammar's refusal of the declaration at `path`, naming a missing field by the
    /// row that would give it.
    fn refused(&mut self, key: &str, path: &str, message: String) {
        let place = self.places.iter().find(|p| p.path == path);
        let range = place.map_or(Range::new(0, 0), |p| p.range);
        let missing = message
            .strip_prefix("missing field `")
            .and_then(|rest| rest.split('`').next());
        let section = DECLARATIONS.iter().find(|d| d.key == key);
        let tables = [section.map_or("Level", |d| d.definition)];
        match missing.and_then(|field| spellings::title(&tables, field)) {
            Some(title) => {
                self.error("missing_field", range, format!("this needs `{title}`"));
            }
            None => self.error("grammar", range, message),
        }
    }
}

/// Reads one section alone in an otherwise empty model, by the grammar's own reader.
fn read_alone(key: &str, section: Value) -> Result<(), String> {
    let mut alone = json!({
        "id": "model", "parameters": [], "random_effects": [],
        "individual_parameters": [], "components": [], "endpoints": [],
    });
    alone[key] = section;
    let read = serde_json::from_value::<ScientificModel>(alone);
    read.map(|_| ()).map_err(|e| e.to_string())
}
