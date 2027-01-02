//! Reading the rows of a figure's document: names, words, and the values the figure format's
//! schema types.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::grammar_text;
use mantra_plot_spec::{Facet, FacetVariable, Figure, FigureProblem};
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::reference::{rows_of, RowForm};
use super::tables::TableDraft;
use super::{schema, FacetDraft, Section, Whole};
use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::syntax::{commas, pieces, trim, Problem, Row};
use crate::vocabulary::{is_plain, label, nearest, normal, phrase, quoted, PlotHeading};

pub(super) struct Reader<'s> {
    pub clean: &'s str,
    pub diagnostics: Vec<Diagnostic>,
    /// Where each path of the figure was written.
    places: Vec<(String, Range)>,
    /// The paths already reported, so the figure's own check does not say one thing twice.
    reported: BTreeSet<String>,
    /// The keys of the rows of `Plot` that were given, read or not.
    given: BTreeSet<String>,
    /// Whether a table's heading names none, so a layer may mean that one.
    pub unnamed_table: bool,
}

/// A row of a section whose key is known, with the name its key gives.
pub(super) struct Given<'d> {
    /// The row's form in [`super::reference::ROWS`].
    pub form: &'static RowForm,
    /// The name in the key, as of `Column NAME`.
    pub name: Option<String>,
    pub key: Range,
    pub value: Range,
    pub row: &'d Row,
}

impl<'s> Reader<'s> {
    pub fn new(clean: &'s str) -> Self {
        Self {
            clean,
            diagnostics: Vec::new(),
            places: Vec::new(),
            reported: BTreeSet::new(),
            given: BTreeSet::new(),
            unnamed_table: false,
        }
    }

    pub fn report(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.push(diagnostic);
    }

    pub fn error(&mut self, code: &str, range: Range, message: impl Into<String>) {
        self.report(Diagnostic::error(code, range, message));
    }

    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    /// Whether the figure's own rows have `key`, in any state.
    pub fn asked(&self, key: &str) -> bool {
        self.given.contains(&normal(key))
    }

    /// Marks a path of the figure as said, so its own check adds nothing there.
    pub fn say(&mut self, path: String) {
        self.reported.insert(path);
    }

    pub fn place(&mut self, path: String, range: Range) {
        self.places.push((path, range));
    }

    pub fn problem(&mut self, problem: &Problem) {
        let mut d = Diagnostic::error(problem.code, problem.range, &problem.message);
        if let Some((range, text)) = &problem.replacement {
            d = d.suggest(*range, text);
        }
        self.report(d);
    }

    pub fn text(&self, range: Range) -> &'s str {
        range.text(self.clean)
    }

    /// A name or a text: plain, or anything at all in quotes.
    pub fn name(&mut self, range: Range) -> Option<String> {
        let text = self.text(range);
        if text.starts_with('"') {
            return match serde_json::from_str::<String>(text) {
                Ok(name) => Some(name),
                Err(_) => {
                    self.error(
                        "unreadable",
                        range,
                        format!("{text} is not one text in quotes"),
                    );
                    None
                }
            };
        }
        if is_plain(text) {
            return Some(text.into());
        }
        let d = Diagnostic::error(
            "name",
            range,
            "a name or a text with anything but letters, digits, `_` and `.` is written in quotes",
        );
        self.report(d.suggest(range, Value::String(text.into()).to_string()));
        None
    }

    /// The rows of a section whose keys it has, each once but for those that repeat.
    pub fn rows<'d>(&mut self, section: &Section<'d>) -> Vec<Given<'d>> {
        let forms = rows_of(section.kind);
        let mut seen: BTreeMap<String, Range> = BTreeMap::new();
        let mut out = Vec::new();
        for row in &section.rows {
            let key = self.text(row.key);
            let words = pieces(self.clean, row.key);
            let named = forms.iter().find(|f| {
                let first = f.key.strip_suffix(" NAME");
                first.is_some_and(|w| words.len() > 1 && normal(self.text(words[0])) == normal(w))
            });
            let form = named.or_else(|| forms.iter().find(|f| normal(f.key) == normal(key)));
            let Some(form) = form else {
                let keys: Vec<&str> = forms.iter().map(|f| f.key).collect();
                let heading = section.kind.words();
                let mut d = Diagnostic::error(
                    "unknown_field",
                    row.key,
                    format!("`{heading}` has no row `{key}`; it has {}", keys.join(", ")),
                );
                for near in nearest(key, keys.iter().copied().filter(|k| !k.contains("NAME"))) {
                    d = d.suggest(row.key, near);
                }
                self.report(d);
                continue;
            };
            let name = match named {
                None => None,
                Some(_) => {
                    let at = Range::new(words[1].start, row.key.end);
                    match self.name(at) {
                        Some(name) => Some(name),
                        None => continue,
                    }
                }
            };
            let id = format!("{}|{}", form.key, name.clone().unwrap_or_default());
            let first = seen.insert(id, row.key).filter(|_| !form.repeats);
            if let Some(first) = first {
                self.report(
                    Diagnostic::error(
                        "duplicate_field",
                        row.key,
                        format!("`{key}` is given twice"),
                    )
                    .related(first, "first given here"),
                );
                continue;
            }
            out.push(Given {
                form,
                name,
                key: row.key,
                value: row.value.expect("a row without a value is no row"),
                row,
            });
        }
        out
    }

    /// Reads a value typed by `schema`.
    pub fn value<T: DeserializeOwned>(&mut self, schema: &Value, range: Range) -> Option<T> {
        let text = self.text(range);
        self.typed(schema, text.to_string(), range)
    }

    /// Reads `text`, which stands at `range` and may have `from table` blanked out of it.
    fn typed<T: DeserializeOwned>(
        &mut self,
        schema: &Value,
        text: String,
        range: Range,
    ) -> Option<T> {
        let prepared = Prepared::of(text, schema);
        match grammar_text::parse_as(schema, &prepared.text) {
            Ok(value) => match serde_json::from_value(value) {
                Ok(value) => Some(value),
                Err(e) => {
                    self.error(
                        "grammar",
                        range,
                        format!("the figure format does not take this: {e}"),
                    );
                    None
                }
            },
            Err(e) => {
                let start = range.start + prepared.at(e.column - 1);
                let start = start.min(range.end.saturating_sub(1)).max(range.start);
                let rest = &self.clean[start..range.end];
                let end = rest
                    .find([',', ')', '}', ']'])
                    .filter(|end| *end > 0)
                    .map_or(range.end, |end| start + end);
                let at = trim(self.clean, Range::new(start, end));
                self.error("unreadable", at, e.message);
                None
            }
        }
    }

    /// Reads a scale, whose levels may be a table's own: `levels = from table`.
    fn scale<T: DeserializeOwned>(&mut self, schema: &Value, range: Range) -> (Option<T>, bool) {
        let (text, from_table) = without_from_table(self.text(range));
        (self.typed(schema, text, range), from_table)
    }

    /// The rows of `Plot`.
    pub fn plot(&mut self, section: &Section<'_>, whole: &mut Whole) {
        let line = section.heading;
        whole.title = line.id.and_then(|id| self.name(id));
        for row in self.rows(section) {
            let key = normal(row.form.key);
            self.given.insert(key.clone());
            let at = row.value;
            let axis = |whole: &mut Whole, name, from_table| {
                if from_table {
                    whole.levels.push((name, at));
                }
            };
            match key.as_str() {
                "analysis" => whole.analysis = self.name(at),
                "x axis" => {
                    let (scale, from_table) = self.scale(schema::of_figure("x"), at);
                    whole.x = scale;
                    axis(whole, "X", from_table);
                    self.place("x".into(), at);
                }
                "y axis" => {
                    let (scale, from_table) = self.scale(schema::of_figure("y"), at);
                    whole.y = scale;
                    axis(whole, "Y", from_table);
                    self.place("y".into(), at);
                }
                "z axis" => {
                    whole.z = self.value(schema::of_figure("z"), at);
                    self.place("z".into(), at);
                }
                "fill" => {
                    let (scale, from_table) = self.scale(schema::of_figure("fill"), at);
                    whole.fill = scale;
                    axis(whole, "Fill", from_table);
                    self.place("fill".into(), at);
                }
                "aspect" => {
                    whole.aspect = self.value(schema::of_figure("aspect"), at);
                    self.place("aspect".into(), at);
                }
                "scene" => {
                    whole.scene = self.value(schema::of_figure("scene"), at);
                    self.place("scene".into(), at);
                }
                "frame" => {
                    whole.frame = self.value(schema::of_figure("frame"), at);
                    self.place("frame".into(), at);
                }
                "note" => whole.notes.extend(self.name(at)),
                "annotation" => {
                    let read = self.value(schema::item_of("annotations"), at);
                    whole.annotations.extend(read);
                }
                "panel note" => {
                    let read = self.value(schema::item_of("panel_notes"), at);
                    whole.panel_notes.extend(read);
                }
                _ => {
                    // `Input NAME = fit bundle`
                    if normal(self.text(at)) != "fit bundle" {
                        let message = "an input of a figure is a `fit bundle`: the run `mantra fit --bundle` writes";
                        self.error("unknown_word", at, message);
                    }
                    let name = row.name.expect("an input has a name");
                    whole.inputs.push((name, row.key));
                }
            }
        }
    }

    /// The rows of a facet.
    pub fn facet(&mut self, section: &Section<'_>) -> Option<FacetDraft> {
        let heading = section.heading.range;
        let wrap = section.kind == PlotHeading::FacetWrap;
        let kind = if wrap { "wrap" } else { "grid" };
        let mut levels = Vec::new();
        let (mut scales, mut empty, mut columns) = (None, None, None);
        // The variables in the order of their columns: `Column`, or `Rows` and then `Columns`.
        let mut variables: Vec<(&'static str, Range, FacetVariable)> = Vec::new();
        let mut stated: Vec<(usize, &'static str)> = Vec::new();
        let list = &schema::of_facet("wrap", "variables")["items"]["properties"]["levels"];
        for row in self.rows(section) {
            let at = row.value;
            let key = normal(row.form.key);
            let (axis, part) = match key.as_str() {
                "scales" => {
                    scales = self.value(schema::of_facet(kind, "scales"), at);
                    continue;
                }
                "empty" => {
                    empty = self.value(schema::of_facet(kind, "empty"), at);
                    continue;
                }
                "columns" if wrap => {
                    columns = self.value(schema::of_facet("wrap", "columns"), at);
                    self.place("facet.columns".into(), at);
                    continue;
                }
                "column" => ("Column", "column"),
                "label" => ("Column", "label"),
                "levels" => ("Column", "levels"),
                "rows" => ("Rows", "column"),
                "rows label" => ("Rows", "label"),
                "rows levels" => ("Rows", "levels"),
                "columns" => ("Columns", "column"),
                "columns label" => ("Columns", "label"),
                _ => ("Columns", "levels"),
            };
            if part == "column" {
                if let Some(column) = self.name(at) {
                    let variable = FacetVariable {
                        column,
                        label: String::new(),
                        levels: Vec::new(),
                    };
                    variables.push((axis, at, variable));
                }
                continue;
            }
            let Some(i) = variables.iter().rposition(|(a, _, _)| *a == axis) else {
                let message = format!("`{axis} = NAME`, the column, comes before this");
                self.error("missing_field", row.key, message);
                continue;
            };
            if stated.contains(&(i, part)) {
                self.error(
                    "duplicate_field",
                    row.key,
                    "this is given twice for one column",
                );
                continue;
            }
            stated.push((i, part));
            if part == "label" {
                variables[i].2.label = self.name(at).unwrap_or_default();
            } else if normal(self.text(at)) == "from table" {
                levels.push((variables[i].2.column.clone(), at));
            } else {
                variables[i].2.levels = self.value(list, at).unwrap_or_default();
            }
        }
        let mut whole = true;
        for (i, (axis, at, _)) in variables.iter().enumerate() {
            let prefix = if *axis == "Column" {
                String::new()
            } else {
                format!("{axis} ")
            };
            for part in ["label", "levels"] {
                if !stated.contains(&(i, part)) {
                    let row = label(&format!("{prefix}{part}"));
                    self.error(
                        "missing_field",
                        *at,
                        format!("the panels of this column need `{row} = ...`"),
                    );
                    whole = false;
                }
            }
        }
        let asked = |key: &str| section.rows.iter().any(|r| normal(self.text(r.key)) == key);
        if variables.is_empty() {
            let (column, columns) = (asked("column"), asked("columns") || asked("rows"));
            if wrap && !column || !wrap && !columns {
                let row = if wrap {
                    "`Column = NAME`"
                } else {
                    "`Rows = NAME` or `Columns = NAME`"
                };
                self.error(
                    "missing_field",
                    heading,
                    format!("the facet names no column: {row}"),
                );
            }
            return None;
        }
        if wrap && !asked("columns") {
            self.error(
                "missing_field",
                heading,
                "the facet needs `Columns = N`, how many panels stand side by side",
            );
        }
        let mut of = |axis: &str| {
            let at = variables.iter().position(|(a, _, _)| *a == axis)?;
            Some(variables.remove(at).2)
        };
        let facet = if wrap {
            let columns = columns?;
            Facet::Wrap {
                variables: std::iter::from_fn(|| of("Column")).collect(),
                columns,
                scales: scales.unwrap_or_default(),
                empty: empty.unwrap_or_default(),
            }
        } else {
            Facet::Grid {
                rows: of("Rows"),
                cols: of("Columns"),
                scales: scales.unwrap_or_default(),
                empty: empty.unwrap_or_default(),
            }
        };
        whole.then_some(FacetDraft {
            facet,
            heading,
            levels,
        })
    }

    /// Reports what the figure's own check refuses, at the row it names. What it says of a table
    /// that could not be read whole was said there already.
    pub fn refused(&mut self, problem: &FigureProblem, tables: &[TableDraft], figure: &Figure) {
        let path = problem.path.as_str();
        if self.reported.contains(path) {
            return;
        }
        let index = |list: &str| -> Option<usize> {
            let rest = path.strip_prefix(list)?.strip_prefix('[')?;
            rest.split_once(']')?.0.parse().ok()
        };
        if index("tables").is_some_and(|t| tables[t].is_broken()) {
            return;
        }
        if let Some(layer) = index("layers") {
            let id = figure.layers[layer].table.as_ref();
            let table = tables.iter().find(|t| Some(&t.id) == id);
            let of_table = path.contains("].mapping") || path.ends_with("].table");
            // An unread table has no rows, so a grid or a vertex in it is not missing.
            let unread = |t: &TableDraft| t.waiting && path.ends_with("].table");
            if table.is_some_and(|t| t.is_broken() && of_table || unread(t)) {
                return;
            }
        }
        let held = self
            .places
            .iter()
            .filter(|(at, _)| {
                path.strip_prefix(at.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
            })
            .max_by_key(|(at, _)| at.len())
            .map(|(_, range)| *range);
        let range = held.unwrap_or_else(|| Range::new(0, self.clean.find('\n').unwrap_or(0)));
        self.error("plot", range, problem.message.clone());
    }
}

/// `text` with the words `from table` outside its strings replaced by an empty list as long as
/// they are, and whether it had them.
fn without_from_table(text: &str) -> (String, bool) {
    let all = pieces(text, Range::new(0, text.len()));
    for pair in all.windows(2) {
        let (from, table) = (pair[0].text(text), pair[1].text(text));
        let tail = table.find([')', ',']).unwrap_or(table.len());
        // `levels=from` is one piece where no space stands around the `=`.
        let head = from.rfind('=').map_or(0, |i| i + 1);
        if from[head..].eq_ignore_ascii_case("from") && table[..tail].eq_ignore_ascii_case("table")
        {
            let (start, end) = (pair[0].start + head, pair[1].start + tail);
            let mut out = text[..start].to_string();
            out.push_str("[]");
            out.push_str(&" ".repeat(end - start - 2));
            out.push_str(&text[end..]);
            return (out, true);
        }
    }
    (text.into(), false)
}

/// A value's text as the schema reader takes it, with what was changed in front of a column.
struct Prepared {
    text: String,
    /// Added in front of everything.
    added: usize,
    /// How much shorter the first words became, and where they end.
    joined: (usize, usize),
}

impl Prepared {
    fn of(text: String, schema: &Value) -> Self {
        let same = |text| Self {
            text,
            added: 0,
            joined: (0, 0),
        };
        if schema::is_list(schema) && !text.starts_with('[') {
            return Self {
                text: format!("[{text}]"),
                added: 1,
                joined: (0, 0),
            };
        }
        // `not stated` and `error bar` are one word of the format.
        let head = text[..text.find('(').unwrap_or(text.len())].trim_end();
        let word = normal(head).replace(' ', "_");
        if head != word && schema::words(schema).contains(&word.as_str()) {
            let text = format!("{word}{}", &text[head.len()..]);
            return Self {
                text,
                added: 0,
                joined: (head.len() - word.len(), word.len()),
            };
        }
        same(text)
    }

    /// Where the byte `at` of the prepared text stands in what was written.
    fn at(&self, at: usize) -> usize {
        let at = at.saturating_sub(self.added);
        at + if at >= self.joined.1 {
            self.joined.0
        } else {
            0
        }
    }
}

/// The items of a comma list, its brackets optional; none for an empty one.
pub(super) fn items(clean: &str, range: Range) -> Vec<Range> {
    let text = range.text(clean);
    let inside = if text.starts_with('[') && text.ends_with(']') {
        trim(clean, Range::new(range.start + 1, range.end - 1))
    } else {
        range
    };
    if inside.start == inside.end {
        return Vec::new();
    }
    commas(clean, inside)
}

/// Names as a message lists them.
pub(super) fn listed<'n>(names: impl IntoIterator<Item = &'n str>) -> String {
    let all: Vec<String> = names.into_iter().map(quoted).collect();
    match all.as_slice() {
        [] => "none".into(),
        all => all.join(", "),
    }
}

/// An aesthetic or a word of the format as a document writes it.
pub(super) fn spelled(word: &str) -> String {
    phrase(word)
}
