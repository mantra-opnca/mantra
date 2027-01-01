//! A `Composition` document: which models of other files it names, and how they are connected.
//!
//! Nothing here reads another file. What comes of it is a [`Draft`], the composition document but
//! for the hashes of its children, which [`crate::composition`] fills in from the files.

use mantra_model::composition::document::{
    MODEL_COMPOSITION_SCHEMA, MODEL_COMPOSITION_SCHEMA_V1ALPHA1, PROCESSING_NAMESPACE,
};
use serde_json::{json, Map, Value};

use super::{Assembler, Assembly, Place, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::spellings;
use crate::syntax::{is_connect_row, is_dose_row, is_group_row, Row};
use crate::vocabulary::Heading;

/// The child a row names to read an `Exposure`, `exposure.AUC24`. A composition whose own child
/// has this name reads it as `processing.AUC24`, the grammar's word.
pub(crate) const EXPOSURE: &str = "exposure";

/// The metric of a `v1alpha1` node, which the grammar has as a node of its own.
pub(crate) const CUMULATIVE: &str = "cumulative_integral";

/// A composition as its document says it, its children still files.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Draft {
    pub heading: Range,
    /// The `mantra.model-composition` document, each child without its hash.
    pub document: Value,
    /// Each `Hash` row: the child, the hash and the hash's place.
    pub pins: Vec<(String, String, Range)>,
    /// Where each path of the document was written.
    pub places: Vec<(String, Range)>,
}

impl Draft {
    /// Where the narrowest path that holds `path` was written.
    pub fn place(&self, path: &str) -> Range {
        let holds = |at: &str| {
            path.strip_prefix(at)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
        };
        let places = self.places.iter().filter(|(at, _)| holds(at));
        places
            .max_by_key(|(at, _)| at.len())
            .map_or(self.heading, |(_, range)| *range)
    }
}

/// Whether a document is a composition.
pub(super) fn is_composition(sections: &[Section]) -> bool {
    sections
        .iter()
        .any(|s| s.line.heading == Heading::Composition)
}

/// Whether a row is the composition's own, whatever heading it is written under.
fn is_of_the_composition(text: &str) -> bool {
    is_connect_row(text) || is_dose_row(text)
}

impl<'d> Assembler<'d> {
    /// Reads a composition's sections.
    pub(super) fn composed(mut self, sections: &[Section<'d>]) -> Assembly {
        let first = sections
            .iter()
            .find(|s| s.line.heading == Heading::Composition)
            .expect("a composition");
        let heading = first.line.range;
        let id = first.id.clone().unwrap_or("composition".into());
        self.declare("model", &id, first.line.id.unwrap_or(heading));
        let mut said = json!({});
        let mut nodes = Vec::new();
        let mut definitions = Map::new();
        for section in sections {
            self.seen.clear();
            match section.line.heading {
                Heading::Composition if section.line.range != heading => self.report(
                    Diagnostic::error(
                        "duplicate_model",
                        section.line.range,
                        "a document says one composition",
                    )
                    .related(heading, "the first is here"),
                ),
                Heading::Composition => {}
                Heading::Exposure => {
                    let node = self.exposure(section, nodes.len());
                    nodes.push(node);
                }
                Heading::Declaration(d) if d.key == "unit_definitions" => {
                    self.declaration(section, d, &mut definitions);
                }
                other if other.is_beside_the_model() => {}
                other => self.report(
                    Diagnostic::error(
                        "misplaced_section",
                        section.line.range,
                        format!(
                            "`{}` is a section of a model; a composition has none of its own, so \
                             it belongs in the file of one of its children",
                            other.words()
                        ),
                    )
                    .related(heading, "the composition is here"),
                ),
            }
        }
        // `Connect` and `Dose into` are the composition's under an exposure too.
        self.seen.clear();
        for section in sections {
            let own = section.line.range == heading;
            for row in &section.rows {
                if own || is_of_the_composition(row.range.text(self.clean)) {
                    self.composition_row(row, &mut said);
                }
            }
        }
        let draft = self.draft(heading, &id, said, nodes, definitions);
        let accessories = self.accessories(sections);
        Assembly {
            document: json!({"scientific_model": {"id": id}}),
            requires: false,
            places: self.places,
            declared: self.declared,
            diagnostics: self.diagnostics,
            root: heading,
            rootless: false,
            accessories,
            composition: Some(draft),
        }
    }

    /// Reads one row of the composition, and keeps where each item of a list was written.
    fn composition_row(&mut self, row: &'d Row, said: &mut Value) {
        if row.problem.is_some() {
            return;
        }
        let words = Heading::Composition.words();
        let text = row.range.text(self.clean);
        let count = |said: &Value, list: &str| said[list].as_array().map_or(0, Vec::len);
        let lists = ["children", "links", "shared_parameters", "joint_blocks"];
        let before = lists.map(|list| count(said, list));
        if !self.spelled_row(words, None, None, row, "composition", said) {
            if is_connect_row(text) {
                self.error(
                    "unreadable",
                    row.range,
                    "a connection is `Connect CHILD.OUTPUT -> CHILD.INPUT`, and after that \
                     `times N [UNIT]` or `converting [UNIT] to [UNIT]` where the units differ",
                );
                return;
            }
            let keys = self.spelled_keys(words, None);
            let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
            self.unknown_row(row.key, &keys);
            return;
        }
        for (list, before) in lists.into_iter().zip(before) {
            if count(said, list) > before {
                self.place(format!("composition.{list}[{before}]"), row.range, None);
            }
        }
        if count(said, "children") > before[0] {
            let name = said["children"][before[0]]["namespace"].clone();
            let name = name.as_str().unwrap_or_default();
            // `Model` and a space, then the name.
            let at = text.len() - text["Model".len()..].trim_start().len();
            let range = Range::new(row.range.start + at, row.key.end);
            self.declare("child", name, range);
        }
    }

    /// Reads an `Exposure` as the processing node it is.
    fn exposure(&mut self, section: &Section<'d>, index: usize) -> Value {
        let id = section.id.clone().unwrap_or_default();
        let at = section.line.range;
        let path = format!("composition.processing[{index}]");
        if section.id.is_some() {
            self.declare("exposure", &id, section.line.id.unwrap_or(at));
        }
        self.place(&path, at, None);
        let words = Heading::Exposure.words();
        let before = self.diagnostics.len();
        let mut said = json!({});
        let mut header = None;
        for row in &section.rows {
            let text = row.range.text(self.clean);
            if row.problem.is_some() || is_of_the_composition(text) {
                continue;
            }
            if row.value.is_none() && is_group_row(text) {
                let end = row.range.start + text.trim_end_matches(':').trim_end().len();
                header = Some(Range::new(row.range.start, end));
                continue;
            }
            if !self.spelled_row(words, None, header, row, &path, &mut said) {
                let keys = self.spelled_keys(words, header);
                let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
                self.unknown_row(row.key, &keys);
            }
        }
        if self.failed_since(before) {
            return Value::Null;
        }
        let cumulative = said["metric"]["kind"] == CUMULATIVE;
        let needed: &[&str] = if cumulative {
            &["from", "unit"]
        } else {
            &["from", "metric", "unit", "window", "availability"]
        };
        let missing: Vec<String> = needed
            .iter()
            .filter(|field| said.get(**field).is_none())
            .filter_map(|field| spellings::title(&[words], field))
            .map(|title| format!("`{title}`"))
            .collect();
        if !missing.is_empty() {
            let message = format!("`Exposure` needs {}", missing.join(", "));
            self.error("missing_field", at, message);
            return Value::Null;
        }
        said["id"] = json!(id);
        said["kind"] = json!("processed");
        if cumulative {
            let over = ["window", "availability", "source"];
            if let Some(field) = over.iter().find(|f| said.get(**f).is_some()) {
                let title = spellings::title(&[words], field).unwrap_or_default();
                let message = format!(
                    "a cumulative integral runs from the state start and has no `{title}`; for a \
                     window, write `Metric = integral`"
                );
                self.error("unknown_field", at, message);
                return Value::Null;
            }
            said["kind"] = json!("integral");
            said.as_object_mut().expect("a node").remove("metric");
        }
        said
    }

    /// The draft of what the rows said, with what no child is needed to find wrong.
    fn draft(
        &mut self,
        heading: Range,
        id: &str,
        mut said: Value,
        nodes: Vec<Value>,
        mut definitions: Map<String, Value>,
    ) -> Draft {
        let fields = said.as_object_mut().expect("rows");
        let version = match fields.remove("version").as_ref().and_then(Value::as_str) {
            Some("v1alpha1") => MODEL_COMPOSITION_SCHEMA_V1ALPHA1,
            _ => MODEL_COMPOSITION_SCHEMA,
        };
        let hashes = fields.remove("hashes").unwrap_or_default();
        fields.insert("schema_version".into(), json!(version));
        fields.insert("id".into(), json!(id));
        if !nodes.is_empty() {
            fields.insert("processing".into(), json!(nodes));
        }
        if let Some(defined) = definitions.remove("unit_definitions") {
            fields.insert("unit_definitions".into(), defined);
        }
        let named = |children: &Value, name: &str| {
            let mut children = children.as_array().into_iter().flatten();
            children.any(|c| c["namespace"] == name)
        };
        if said.get("children").is_none() {
            self.error(
                "missing_field",
                heading,
                "a composition needs a row `Model NAME = \"PATH\"` for each of its models",
            );
        }
        if !named(&said["children"], EXPOSURE) {
            let links = said.get_mut("links").and_then(Value::as_array_mut);
            for link in links.into_iter().flatten() {
                if link["from"]["child"] == EXPOSURE {
                    link["from"]["child"] = json!(PROCESSING_NAMESPACE);
                }
            }
        }
        let places: Vec<(String, Range)> = self
            .places
            .iter()
            .filter_map(|Place { path, range, .. }| {
                Some((path.strip_prefix("composition.")?.to_string(), *range))
            })
            .collect();
        let draft = Draft {
            heading,
            document: said,
            pins: Vec::new(),
            places,
        };
        let mut pins = Vec::new();
        let hashes = hashes.as_array().into_iter().flatten();
        for (i, pin) in hashes.enumerate() {
            let of = |field: &str| pin[field].as_str().unwrap_or_default().to_string();
            let child = of("namespace");
            let range = draft.place(&format!("hashes[{i}].semantic_hash"));
            if !named(&draft.document["children"], &child) {
                let message = format!("the composition has no child `{child}` to pin");
                self.error("undeclared_name", range, message);
            }
            pins.push((child, of("semantic_hash"), range));
        }
        Draft { pins, ..draft }
    }
}
