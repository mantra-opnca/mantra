//! A document that is a figure (issue #516): `Plot`, its `Table`s and its `Layer`s, read into an
//! ordinary `mantra.plot-spec/v1alpha2`. `docs/model-text.md`, "Figures", is the language.
//!
//! The figure format is the only judge of a figure. What it refuses is placed at the row that gave
//! the field it names, and at the heading where no row did. A document names its columns, and
//! nothing is read from how a column is spelled.

mod examples;
mod layers;
mod read;
mod reference;
mod reports;
mod schema;
mod tables;

use mantra_plot_spec::{
    BuilderId, ColumnValues, Facet, FacetVariable, Figure, Layer, Provenance, Scale, SourceRef,
};
use std::collections::{BTreeMap, BTreeSet};

use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::syntax::{self, Document, Item, Row};
use crate::vocabulary::{Heading, PlotHeading};
use layers::LayerDraft;
use read::Reader;
use tables::TableDraft;

pub(crate) use reference::page;
pub use reports::{CellKind, ReportTable, REPORTS};

/// The values of one column of a fit's report, one per row; `None` where the report has none.
#[derive(Debug, Clone, PartialEq)]
pub enum Cells {
    Number(Vec<Option<f64>>),
    Text(Vec<Option<String>>),
}

/// The rows of a fit's report.
#[derive(Debug, Clone, PartialEq)]
pub struct ReportRows {
    /// The columns of the [`ReportTable`] asked for, by name.
    pub columns: BTreeMap<String, Cells>,
    /// The file read, as the figure's provenance names it.
    pub source: SourceRef,
    /// What the report says it could not compute, printed with the figure.
    pub notes: Vec<String>,
}

/// A fit given for an input of a figure.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BoundInput {
    /// What the figure's provenance says of it: the model, the run and the objective.
    pub provenance: Provenance,
    /// What is printed with the figure, such as a fit that did not converge.
    pub notes: Vec<String>,
}

/// What a figure's document reads and this crate does not.
pub trait PlotHost {
    /// The bytes of the file `path`, as the document names it.
    fn file(&self, path: &str) -> Result<Vec<u8>, String>;

    /// The fit given for `input`; none where none was given.
    fn input(&self, input: &str) -> Option<Result<BoundInput, String>> {
        let _ = input;
        None
    }

    /// The rows of `table` in the fit given for `input`.
    fn rows(&self, input: &str, table: &ReportTable) -> Result<ReportRows, String> {
        Err(format!(
            "nothing here reads {} from a fit",
            table.spelled(input)
        ))
    }
}

/// A figure's document as one version of its text says it.
#[derive(Debug, Clone)]
pub struct PlotAnalysis {
    /// The caller's version of the text.
    pub version: i64,
    /// What is wrong, in the order of the text.
    pub diagnostics: Vec<Diagnostic>,
    /// The names of the fits it reads, in order.
    pub inputs: Vec<String>,
    /// The files its tables are read from, as the document names them.
    pub files: Vec<String>,
    /// The figure; none where the document has an error or reads a fit that was not given.
    pub figure: Option<Figure>,
}

impl PlotAnalysis {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    /// The inputs no fit was given for.
    pub fn is_waiting(&self) -> bool {
        self.figure.is_none() && !self.has_errors()
    }
}

/// A heading with its rows.
struct Section<'d> {
    kind: PlotHeading,
    heading: &'d syntax::HeadingLine,
    rows: Vec<&'d Row>,
}

/// What is said of the figure as a whole, as it is read.
#[derive(Default)]
struct Whole {
    title: Option<String>,
    analysis: Option<String>,
    x: Option<Scale>,
    y: Option<Scale>,
    z: Option<Scale>,
    fill: Option<mantra_plot_spec::ColorScale>,
    aspect: Option<mantra_plot_spec::Aspect>,
    scene: Option<mantra_plot_spec::Scene3d>,
    frame: Option<mantra_plot_spec::FrameAxis>,
    notes: Vec<String>,
    annotations: Vec<mantra_plot_spec::Annotation>,
    panel_notes: Vec<mantra_plot_spec::PanelNote>,
    /// The scales whose levels are a table's own, each with the row that says so.
    levels: Vec<(&'static str, Range)>,
    inputs: Vec<(String, Range)>,
}

/// A facet with the variables whose levels are a table's own.
struct FacetDraft {
    facet: Facet,
    heading: Range,
    levels: Vec<(String, Range)>,
}

/// Reads and checks a figure's document, however unfinished.
pub fn analyze_plot(text: &str, version: i64, host: &dyn PlotHost) -> PlotAnalysis {
    let document = syntax::read(text);
    let mut reader = Reader::new(&document.clean);
    let sections = sections(&document, &mut reader);
    let root = sections
        .first()
        .map_or(Range::new(0, 0), |s| s.heading.range);

    let mut whole = Whole::default();
    let mut tables: Vec<TableDraft> = Vec::new();
    let mut layers: Vec<LayerDraft> = Vec::new();
    let mut facet: Option<FacetDraft> = None;
    let mut facet_seen: Option<Range> = None;
    let declared = |reader: &mut Reader, what: &str, id: &str, at: Range, first: Option<Range>| {
        if let Some(first) = first {
            let message = format!("the {what} `{id}` is declared twice");
            reader.report(
                Diagnostic::error("duplicate_declaration", at, message)
                    .related(first, "first declared here"),
            );
        }
        first.is_none()
    };
    for (i, section) in sections.iter().enumerate() {
        let line = section.heading;
        match section.kind {
            PlotHeading::Plot if i > 0 => reader.report(
                Diagnostic::error("duplicate_section", line.range, "a document is one `Plot`")
                    .related(root, "the first is here"),
            ),
            PlotHeading::Plot => {
                reader.plot(section, &mut whole);
            }
            PlotHeading::Table => {
                let Some(id) = line.id.and_then(|id| reader.name(id)) else {
                    reader.unnamed_table = true;
                    continue;
                };
                let first = tables.iter().find(|t| t.id == id).map(|t| t.heading);
                if declared(&mut reader, "table", &id, line.range, first) {
                    let table = reader.table(id, section, &whole.inputs);
                    tables.push(table);
                }
            }
            PlotHeading::Layer => {
                let Some(id) = line.id.and_then(|id| reader.name(id)) else {
                    continue;
                };
                let first = layers.iter().find(|l| l.id == id).map(|l| l.heading);
                if declared(&mut reader, "layer", &id, line.range, first) {
                    let layer = reader.layer(id, section, layers.len());
                    layers.push(layer);
                }
            }
            PlotHeading::FacetWrap | PlotHeading::FacetGrid => {
                if let Some(first) = facet_seen {
                    reader.report(
                        Diagnostic::error(
                            "duplicate_section",
                            line.range,
                            "a figure has one facet",
                        )
                        .related(first, "the first is here"),
                    );
                    continue;
                }
                facet_seen = Some(line.range);
                facet = reader.facet(section);
            }
        }
    }

    // What the tables hold, each read where the host can read it.
    let mut made = Vec::new();
    let mut sources: Vec<SourceRef> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    for (i, table) in tables.iter_mut().enumerate() {
        reader.place(format!("tables[{i}]"), table.heading);
        for (c, column) in table.columns.iter().enumerate() {
            reader.place(format!("tables[{i}].columns[{c}]"), column.range);
        }
        files.extend(table.file());
        made.push(table.load(&mut reader, host, &mut sources));
    }
    let waiting: Vec<bool> = tables.iter().map(|t| t.waiting).collect();

    for layer in &layers {
        reader.names_of(layer, &tables);
    }
    if layers.is_empty() && !reader.has_errors() {
        reader.error(
            "missing_field",
            root,
            "the figure draws nothing: `Layer NAME from TABLE` says what it draws",
        );
    }
    for (axis, scale) in [("X", whole.x.is_some()), ("Y", whole.y.is_some())] {
        let asked = reader.asked(&format!("{axis} axis"));
        if !scale && !asked && i_is_plot(&sections) {
            reader.error(
                "missing_field",
                root,
                format!("the figure has no `{axis} axis`: `{axis} axis = continuous(label = \"...\")`, or `discrete(label = \"...\", levels = ...)`"),
            );
        }
    }

    let mut inputs: Vec<(String, Option<BoundInput>)> = Vec::new();
    for (name, range) in &whole.inputs {
        let read = tables.iter().any(|t| t.reads(name));
        if !read {
            reader.report(Diagnostic::new(
                Severity::Warning,
                "unread_input",
                *range,
                format!("no table reads `{name}`"),
            ));
        }
        match host.input(name) {
            None => {
                reader.report(Diagnostic::new(
                    Severity::Note,
                    "fit_not_given",
                    *range,
                    format!(
                        "no fit is given for `{name}` (`--input {name}=RUN`), so what reads it is \
                         checked by its columns alone"
                    ),
                ));
                inputs.push((name.clone(), None));
            }
            Some(Ok(bound)) => inputs.push((name.clone(), Some(bound))),
            Some(Err(message)) => {
                let message = format!("the fit given for `{name}` cannot be read: {message}");
                reader.error("report", *range, message);
            }
        }
    }

    // The levels a scale or a facet takes from its table, in the order they are met.
    let missing_levels = waiting.iter().any(|w| *w);
    for (axis, range) in std::mem::take(&mut whole.levels) {
        let found = levels_of(axis, &layers, &made);
        if found.is_empty() && !missing_levels && !reader.has_errors() {
            reader.error(
                "column",
                range,
                format!("`from table` takes the values of a text column, and no layer maps one to {axis}"),
            );
        }
        match axis {
            "X" => set_levels(&mut whole.x, found),
            "Y" => set_levels(&mut whole.y, found),
            _ => {
                if let Some(mantra_plot_spec::ColorScale::Discrete { levels, .. }) = &mut whole.fill
                {
                    *levels = found;
                }
            }
        }
    }
    let facet = facet.map(|mut draft| {
        for (column, range) in std::mem::take(&mut draft.levels) {
            let carried = made.iter().filter_map(|t| t.column(&column));
            let found = distinct(carried.map(|c| &c.values));
            if found.is_empty() && !missing_levels && !reader.has_errors() {
                let message =
                    format!("`from table` takes the values of `{column}`, and no table has any");
                reader.error("column", range, message);
            }
            for variable in variables(&mut draft.facet) {
                if variable.column == column {
                    variable.levels = found.clone();
                }
            }
        }
        reader.place("facet".into(), draft.heading);
        draft.facet
    });

    let figure = figure(&whole, &layers, made, facet);
    let figure = figure.map(|mut figure| {
        for problem in figure.problems(&[]) {
            reader.refused(&problem, &tables, &figure);
        }
        figure.provenance = provenance(&inputs, sources);
        let bound = inputs.iter().filter_map(|(_, b)| b.as_ref());
        let notes = bound.flat_map(|b| &b.notes).cloned();
        figure.notes.extend(notes);
        for (i, table) in tables.iter().enumerate() {
            let of_it = layers.iter().filter(|l| l.draws(&table.id));
            let read: BTreeSet<&str> = of_it
                .flat_map(|l| l.mapping.iter().map(|m| m.column.as_str()))
                .collect();
            figure.notes.extend(table.notes(&figure.tables[i], &read));
        }
        figure
    });
    let mut diagnostics = reader.diagnostics;
    diagnostics.sort_by_key(|d| (d.range.start, d.severity));
    let good = diagnostics.iter().all(|d| d.severity != Severity::Error);
    PlotAnalysis {
        version,
        diagnostics,
        inputs: whole.inputs.into_iter().map(|(name, _)| name).collect(),
        files,
        figure: figure.filter(|_| good && !missing_levels && inputs.iter().all(|i| i.1.is_some())),
    }
}

fn i_is_plot(sections: &[Section<'_>]) -> bool {
    sections
        .first()
        .is_some_and(|s| s.kind == PlotHeading::Plot)
}

/// The document's sections, its lost lines reported.
fn sections<'d>(document: &'d Document, reader: &mut Reader) -> Vec<Section<'d>> {
    let mut out: Vec<Section> = Vec::new();
    for item in &document.items {
        match item {
            Item::Blank | Item::Comment(_) => {}
            Item::Heading(heading) => {
                if let Some(problem) = &heading.problem {
                    reader.problem(problem);
                }
                if let Heading::Plot(kind) = heading.heading {
                    out.push(Section {
                        kind,
                        heading,
                        rows: Vec::new(),
                    });
                }
            }
            Item::Row(row) => {
                if let Some(problem) = &row.problem {
                    reader.problem(problem);
                } else if row.value.is_none_or(|v| v.start == v.end) || row.key.start == row.key.end
                {
                    reader.error(
                        "not_a_row",
                        row.range,
                        "this is neither a heading of a figure nor a row `NAME = VALUE`",
                    );
                } else if let Some(section) = out.last_mut() {
                    section.rows.push(row);
                }
            }
        }
    }
    out
}

/// The facet's variables, to be changed.
fn variables(facet: &mut Facet) -> Vec<&mut FacetVariable> {
    match facet {
        Facet::Grid { rows, cols, .. } => rows.iter_mut().chain(cols.iter_mut()).collect(),
        Facet::Wrap { variables, .. } => variables.iter_mut().collect(),
    }
}

fn set_levels(scale: &mut Option<Scale>, found: Vec<String>) {
    if let Some(Scale::Discrete { levels, .. }) = scale {
        *levels = found;
    }
}

/// The distinct values of text columns in the order they are met, a category's levels in theirs.
fn distinct<'v>(columns: impl Iterator<Item = &'v ColumnValues>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for values in columns {
        let levels: Vec<&str> = match values {
            ColumnValues::Number { .. } => Vec::new(),
            ColumnValues::Category { levels, .. } => levels.iter().map(String::as_str).collect(),
            ColumnValues::Text { data } => data.iter().flatten().map(String::as_str).collect(),
        };
        for level in levels {
            if !out.iter().any(|l| l == level) {
                out.push(level.into());
            }
        }
    }
    out
}

/// The values the layers place on a scale.
fn levels_of(
    axis: &str,
    layers: &[LayerDraft],
    tables: &[mantra_plot_spec::DataTable],
) -> Vec<String> {
    let aesthetics: &[&str] = match axis {
        "X" => &["x", "xmin", "xmax", "xend"],
        "Y" => &["y", "ymin", "ymax", "yend"],
        _ => &["fill"],
    };
    let columns = layers.iter().flat_map(|layer| {
        let table = layer.table.as_ref().map(|(id, _)| id);
        let table = table.and_then(|id| tables.iter().find(|t| t.id == *id));
        let mapped = layer.mapping.iter();
        let mapped = mapped.filter(|m| aesthetics.contains(&m.aesthetic));
        mapped.filter_map(move |m| table?.column(&m.column))
    });
    distinct(columns.map(|c| &c.values))
}

/// The figure, where everything it cannot be without was read.
fn figure(
    whole: &Whole,
    layers: &[LayerDraft],
    tables: Vec<mantra_plot_spec::DataTable>,
    facet: Option<Facet>,
) -> Option<Figure> {
    let layers: Option<Vec<Layer>> = layers.iter().map(LayerDraft::layer).collect();
    let mut figure = Figure::new(whole.title.clone()?, whole.x.clone()?, whole.y.clone()?);
    figure.analysis = whole.analysis.clone();
    figure.tables = tables;
    figure.layers = layers?;
    figure.facet = facet;
    figure.annotations = whole.annotations.clone();
    figure.notes = whole.notes.clone();
    figure.panel_notes = whole.panel_notes.clone();
    figure.fill = whole.fill.clone();
    figure.aspect = whole.aspect;
    figure.z = whole.z.clone();
    figure.scene = whole.scene.clone();
    figure.frame = whole.frame.clone();
    Some(figure)
}

/// What the figure came from. Of several fits, only what they share is said of the figure; each
/// file read is listed.
fn provenance(inputs: &[(String, Option<BoundInput>)], sources: Vec<SourceRef>) -> Provenance {
    let mut bound = inputs.iter().filter_map(|(_, b)| b.as_ref());
    let mut out = bound
        .next()
        .map_or_else(Provenance::default, |b| b.provenance.clone());
    for other in bound.map(|b| &b.provenance) {
        let keep = |mine: &mut Option<String>, theirs: &Option<String>| {
            if mine != theirs {
                *mine = None;
            }
        };
        keep(&mut out.model_id, &other.model_id);
        keep(&mut out.model_semantic_hash, &other.model_semantic_hash);
        keep(&mut out.events_fingerprint, &other.events_fingerprint);
        keep(&mut out.bundle_id, &other.bundle_id);
        keep(&mut out.run_id, &other.run_id);
        keep(&mut out.objective, &other.objective);
    }
    out.builder = Some(BuilderId {
        name: "mantra-model-text::plot".into(),
        version: env!("CARGO_PKG_VERSION").into(),
    });
    out.sources = sources;
    out
}
