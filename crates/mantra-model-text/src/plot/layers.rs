//! The layers of a figure: which marks, of which quantity, from which columns.

use mantra_plot_spec::{
    required_aesthetics, Geom, GraphLift, IntervalDefinition, Layer, PositionRecord, Qualification,
    SeriesRole, StatRecord, VectorSemantics,
};

use super::read::{listed, spelled, Reader};
use super::tables::{ColumnDraft, TableDraft};
use super::{schema, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::vocabulary::{label, nearest, normal, quoted};

/// A column a layer reads for one aesthetic.
pub(super) struct Mapped {
    pub aesthetic: &'static str,
    pub column: String,
    range: Range,
}

pub(super) struct LayerDraft {
    pub id: String,
    pub heading: Range,
    index: usize,
    /// The table it draws, with where that is named.
    pub table: Option<(String, Range)>,
    pub mapping: Vec<Mapped>,
    /// The layer with everything but its table and mapping; none where a row it needs is not read.
    read: Option<Layer>,
}

impl LayerDraft {
    pub fn draws(&self, table: &str) -> bool {
        self.table.as_ref().is_some_and(|(id, _)| id == table)
    }

    /// The layer, where its rows were read.
    pub fn layer(&self) -> Option<Layer> {
        let mut layer = self.read.clone()?;
        layer.table = self.table.as_ref().map(|(id, _)| id.clone());
        let mapping = self.mapping.iter();
        let mapping = mapping.map(|m| (m.aesthetic.to_string(), m.column.clone().into()));
        let mapping = serde_json::Value::Object(mapping.collect());
        layer.mapping = serde_json::from_value(mapping).expect("every aesthetic is a field");
        Some(layer)
    }
}

/// A geometry as a sentence names it: `a ribbon`, `an error bar`.
fn a_geometry(geom: &Geom) -> String {
    let word = spelled(geom.name());
    let article = if word.starts_with(['a', 'e']) {
        "an"
    } else {
        "a"
    };
    format!("{article} {word}")
}

impl Reader<'_> {
    /// The rows of a layer.
    pub fn layer(&mut self, id: String, section: &Section<'_>, index: usize) -> LayerDraft {
        let line = section.heading;
        let path = format!("layers[{index}]");
        self.place(path.clone(), line.range);
        let before = self.diagnostics.len();
        let table = line.from.and_then(|at| Some((self.name(at)?, at)));
        if let Some((_, at)) = &table {
            self.place(format!("{path}.table"), *at);
        }
        let mut mapping = Vec::new();
        let (mut geom, mut role, mut name) = (None::<Geom>, None::<SeriesRole>, None::<String>);
        let mut layer = Layer::new(&id, "", SeriesRole::Other, Geom::Point);
        // The rows of its interval, with the first of them that is not `Interval` itself.
        let mut interval = IntervalDefinition::described("");
        let mut described = None;
        let mut qualified = false;
        let mut beside: Option<Range> = None;
        for row in self.rows(section) {
            let at = row.value;
            let key = normal(row.form.key);
            let mut place = |field: &str| self.place(format!("{path}.{field}"), at);
            match key.as_str() {
                "geometry" => {
                    place("geom");
                    geom = self.value(schema::of_layer("geom"), at);
                }
                "role" => {
                    place("role");
                    role = self.value(schema::of_layer("role"), at);
                }
                "name" => name = self.name(at),
                "opacity" => {
                    place("opacity");
                    layer.opacity = self.value(schema::of_layer("opacity"), at);
                }
                "outline opacity" => {
                    place("outline_opacity");
                    layer.outline_opacity = self.value(schema::of_layer("outline_opacity"), at);
                }
                "occlude" => {
                    let read = self.value(schema::of_layer("occlude"), at);
                    layer.occlude = read.unwrap_or_default();
                }
                "tiled" => {
                    place("tiled");
                    layer.tiled = self
                        .value(schema::of_layer("tiled"), at)
                        .unwrap_or_default();
                }
                "in legend" => {
                    let read = self.value(schema::of_layer("in_legend"), at);
                    layer.in_legend = read.unwrap_or(true);
                }
                "attached to" => {
                    place("attached_to");
                    layer.attached_to = self.name(at);
                }
                "position" => {
                    let schema = schema::of_layer("position");
                    layer.position = self.value::<PositionRecord>(schema, at);
                }
                "statistic" => {
                    let read = self.value::<StatRecord>(schema::of_layer("stat"), at);
                    layer.stat = read.unwrap_or_default();
                }
                "vector" => {
                    place("vector");
                    let schema = schema::of_layer("vector");
                    layer.vector = self.value::<VectorSemantics>(schema, at);
                }
                "graph lift" => {
                    place("graph_lift");
                    let schema = schema::of_layer("graph_lift");
                    layer.graph_lift = self.value::<GraphLift>(schema, at);
                }
                "interval" => {
                    place("interval");
                    described = Some(at);
                    interval.description = self.name(at).unwrap_or_default();
                }
                "source" | "level" | "scale" | "qualification" => {
                    beside.get_or_insert(row.key);
                    match key.as_str() {
                        "source" => interval.source = self.name(at),
                        "scale" => interval.scale = self.name(at),
                        "level" => {
                            place("interval.level");
                            interval.level = self.value(schema::of_interval("level"), at);
                        }
                        _ => {
                            qualified = true;
                            if let Some(read) = self.qualification(at) {
                                interval.qualification = read;
                            }
                        }
                    }
                }
                _ => {
                    let spelled = key.replace(' ', "_");
                    let aesthetic = schema::aesthetics().find(|a| *a == spelled);
                    let aesthetic = aesthetic.expect("the other rows of a layer are its columns");
                    place(&format!("mapping.{aesthetic}"));
                    if let Some(column) = self.name(at) {
                        mapping.push(Mapped {
                            aesthetic,
                            column,
                            range: at,
                        });
                    }
                }
            }
        }
        match (described, beside) {
            (None, Some(row)) => self.error(
                "missing_field",
                row,
                "this is said of an interval, and the layer has no `Interval = \"...\"` that says what it is",
            ),
            (Some(at), _) if !qualified => self.error(
                "missing_field",
                at,
                "an interval says whether its source qualified it: `Qualification = qualified`, `unqualified(\"why\")` or `not stated`",
            ),
            (Some(_), _) => layer.interval = Some(interval),
            (None, None) => {}
        }
        for (row, given) in [
            ("Geometry = ...`, the marks it draws", geom.is_some()),
            ("Role = ...`, what the quantity is", role.is_some()),
            ("Name = \"...\"`, what the legend calls it", name.is_some()),
        ] {
            let key = normal(&row[..row.find(" = ").expect("a row")]);
            let asked = section.rows.iter().any(|r| normal(self.text(r.key)) == key);
            if !given && !asked {
                let message = format!("the layer `{id}` does not say `{row}");
                self.error("missing_field", line.range, message);
            }
        }
        let good = self.diagnostics.len() == before;
        let read = match (geom, role, name) {
            (Some(geom), Some(role), Some(name)) => {
                layer.geom = geom;
                layer.role = role;
                layer.name = name;
                good.then_some(layer)
            }
            _ => None,
        };
        LayerDraft {
            id,
            heading: line.range,
            index,
            table,
            mapping,
            read,
        }
    }

    /// `qualified`, `not stated` or `unqualified("why")`
    fn qualification(&mut self, at: Range) -> Option<Qualification> {
        let text = self.text(at);
        let inside = text
            .strip_suffix(')')
            .and_then(|t| t.split_once('('))
            .filter(|(word, inside)| {
                normal(word) == "unqualified" && inside.trim_start().starts_with('"')
            });
        if let Some((word, inside)) = inside {
            let start = at.start + word.len() + 1;
            let inside = crate::syntax::trim(self.clean, Range::new(start, start + inside.len()));
            let reason = self.name(inside)?;
            return Some(Qualification::Unqualified { reason });
        }
        self.value(schema::of_interval("qualification"), at)
    }

    /// Whether the table and every column a layer names are there, and the columns its geometry
    /// cannot do without are named.
    pub fn names_of(&mut self, layer: &LayerDraft, tables: &[TableDraft]) {
        let path = format!("layers[{}]", layer.index);
        let Some(read) = &layer.read else {
            return;
        };
        if matches!(read.geom, Geom::Reference { .. }) {
            if let Some((_, at)) = &layer.table {
                let message = "a reference line is drawn across the panel and reads no table: `Layer NAME` alone";
                self.error("plot", *at, message);
                self.say(path.clone());
            }
            for mapped in &layer.mapping {
                let message = "a reference line reads no column: its geometry says where it stands";
                self.error("plot", mapped.range, message);
            }
            return;
        }
        let Some((id, at)) = &layer.table else {
            let message = format!(
                "{} is drawn from a table: `Layer {} from TABLE`",
                a_geometry(&read.geom),
                quoted(&layer.id)
            );
            self.error("missing_field", layer.heading, message);
            self.say(path);
            return;
        };
        let Some(table) = tables.iter().find(|t| t.id == *id) else {
            self.say(path);
            if self.unnamed_table {
                return;
            }
            let known = tables.iter().map(|t| t.id.as_str());
            let message = format!(
                "there is no table `{id}`; the document has {}",
                listed(known.clone())
            );
            let mut d = Diagnostic::error("undeclared_name", *at, message);
            for near in nearest(id, known) {
                d = d.suggest(*at, quoted(&near));
            }
            self.report(d);
            return;
        };
        let names = |numeric: bool| {
            let columns = table.columns.iter();
            listed(
                columns
                    .filter(|c| !numeric || ColumnDraft::is_number(c))
                    .map(|c| c.name.as_str()),
            )
        };
        for mapped in &layer.mapping {
            if table.columns.iter().any(|c| c.name == mapped.column) {
                continue;
            }
            // A column that could not be read is not one that is not there.
            self.say(format!("{path}.mapping.{}", mapped.aesthetic));
            if table.is_broken() {
                continue;
            }
            let message = format!(
                "the table `{id}` has no column `{}`; it has {}",
                mapped.column,
                names(false)
            );
            let mut d = Diagnostic::error("undeclared_name", mapped.range, message);
            for near in nearest(
                &mapped.column,
                table.columns.iter().map(|c| c.name.as_str()),
            ) {
                d = d.suggest(mapped.range, quoted(&near));
            }
            self.report(d);
        }
        let needs = required_aesthetics(&read.geom);
        let lacks: Vec<&str> = needs
            .iter()
            .copied()
            .filter(|need| !layer.mapping.iter().any(|m| m.aesthetic == *need))
            .collect();
        if lacks.is_empty() {
            return;
        }
        let rows = |all: &[&str]| {
            let all: Vec<String> = all.iter().map(|a| label(a)).collect();
            match all.as_slice() {
                [one] => one.clone(),
                [start @ .., last] => format!("{} and {last}", start.join(", ")),
                [] => String::new(),
            }
        };
        let is = if lacks.len() == 1 { "is" } else { "are" };
        let message = format!(
            "{} needs {}; {} {is} missing. The number columns of `{id}`: {}",
            a_geometry(&read.geom),
            rows(needs),
            rows(&lacks),
            names(true)
        );
        self.error("missing_field", layer.heading, message);
        for lack in lacks {
            self.say(format!("{path}.mapping.{lack}"));
        }
    }
}
