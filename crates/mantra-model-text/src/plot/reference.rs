//! The rows a figure's document takes: what the reader looks a key up in, and what the generated
//! reference page lists.

use std::sync::LazyLock;

use mantra_plot_spec::required_aesthetics;

use super::examples::EXAMPLES;
use super::read::spelled;
use super::{schema, REPORTS};
use crate::vocabulary::{label, Heading, PlotHeading};

/// One row a section takes.
pub(super) struct RowForm {
    /// Its key; ` NAME` at the end where the key has a name.
    pub key: &'static str,
    /// Whether it may stand more than once.
    pub repeats: bool,
    /// What its value is, as the reference shows it.
    value: &'static str,
    about: &'static str,
}

const fn one(key: &'static str, value: &'static str, about: &'static str) -> RowForm {
    RowForm {
        key,
        repeats: false,
        value,
        about,
    }
}

const fn many(key: &'static str, value: &'static str, about: &'static str) -> RowForm {
    RowForm {
        key,
        repeats: true,
        value,
        about,
    }
}

const PLOT: &[RowForm] = &[
    one("Analysis", "TEXT", "the line under the title"),
    one("X axis", "continuous(label = TEXT, unit = TEXT) or discrete(label = TEXT, levels = [TEXT, TEXT])", "needed; `levels = from table` takes the values of the columns mapped to it, as they are met"),
    one("Y axis", "as `X axis`", "needed"),
    one("Z axis", "as `X axis`", "the height of a surface"),
    one("Fill", "continuous(label = TEXT, palette = sequential) or discrete(label = TEXT, levels = [TEXT, TEXT])", "the colour scale of the columns mapped to `Fill`"),
    one("Aspect", "equal", "one unit is one length on both axes"),
    one("Scene", "{camera = {azimuth_deg = N, elevation_deg = N, projection = orthographic}, box_aspect = [N, N, N], max_cells = N}", "the box and camera of a surface"),
    one("Frame", "{label = TEXT, frames = [{id = TEXT, label = TEXT, value = N}]}", "the states an interactive figure steps through"),
    many("Note", "TEXT", "a line under the figure"),
    many("Annotation", "{text = TEXT, x = N, y = N}", "a text at a place"),
    many("Panel note", "{panel = [[COLUMN, LEVEL]], text = TEXT}", "a line in one panel"),
    one("Input NAME", "fit bundle", "a finished fit that a table reads; given by `--input NAME=RUN`"),
];

const TABLE: &[RowForm] = &[
    one(
        "CSV",
        "PATH",
        "the file the columns are read from, beside the document",
    ),
    one(
        "Rows",
        "REPORT(INPUT).ROWS",
        "the rows of a fit's report, listed below",
    ),
    one(
        "Missing",
        "TEXT, TEXT",
        "what a CSV file writes where there is no value",
    ),
    one(
        "Column NAME",
        "number, text or category(levels = [TEXT, TEXT]), then unit = TEXT, role = ROLE",
        "a column; with its values in the document, `number(1, 2, missing)`, `text(\"A\", \"B\")`",
    ),
];

/// The rows of a layer that are no columns.
const LAYER: &[RowForm] = &[
    one("Geometry", "GEOMETRY", "needed: the marks"),
    one(
        "Role",
        "ROLE",
        "needed: what the quantity is; a theme draws each role in its own way",
    ),
    one("Name", "TEXT", "needed: what the legend calls it"),
    one("Opacity", "N", "from 0 to 1"),
    one(
        "Outline opacity",
        "N",
        "of a filled region's edge, from 0 to 1",
    ),
    one(
        "Occlude",
        "true",
        "a filled region hides the layers below it",
    ),
    one(
        "Tiled",
        "true",
        "the rectangles cover a grid with no gap between them",
    ),
    one("In legend", "false", "leaves the layer out of the legend"),
    one(
        "Attached to",
        "LAYER",
        "the layer whose legend entry it shares",
    ),
    one(
        "Position",
        "{kind = WORD, parameters = {NAME = N}}",
        "how the offsets were made",
    ),
    one(
        "Statistic",
        "{transform = WORD, algorithm = TEXT, parameters = {NAME = N}}",
        "how the values were computed before they came here",
    ),
    one(
        "Interval",
        "TEXT",
        "what the interval is; needed by a ribbon and an error bar",
    ),
    one("Source", "TEXT", "how the interval was computed"),
    one("Level", "N", "the interval's nominal coverage"),
    one("Scale", "WORD", "the scale the interval was computed on"),
    one(
        "Qualification",
        "qualified, unqualified(TEXT) or not stated",
        "needed with `Interval`",
    ),
    one(
        "Vector",
        "{kind = WORD, sense = WORD, ...}",
        "what the arrows are, as in the example",
    ),
    one(
        "Graph lift",
        "{surface = LAYER}",
        "draws the vectors on a surface",
    ),
];

const WRAP: &[RowForm] = &[
    many(
        "Column",
        "COLUMN",
        "needed: a panel for each of its values; twice for the combinations of two columns",
    ),
    many(
        "Label",
        "TEXT",
        "needed after each `Column`: what the strip calls it",
    ),
    many(
        "Levels",
        "TEXT, TEXT",
        "needed after each `Column`: the values in order, or `from table`",
    ),
    one("Columns", "N", "needed: how many panels stand side by side"),
    one("Scales", "SCALES", "whether the panels share their axes"),
    one("Empty", "EMPTY", "what becomes of a panel without a value"),
];

const GRID: &[RowForm] = &[
    one(
        "Rows",
        "COLUMN",
        "a row of panels for each of its values; this, `Columns` or both",
    ),
    one("Rows label", "TEXT", "needed with `Rows`"),
    one(
        "Rows levels",
        "TEXT, TEXT",
        "needed with `Rows`, or `from table`",
    ),
    one(
        "Columns",
        "COLUMN",
        "a column of panels for each of its values",
    ),
    one("Columns label", "TEXT", "needed with `Columns`"),
    one(
        "Columns levels",
        "TEXT, TEXT",
        "needed with `Columns`, or `from table`",
    ),
    one("Scales", "SCALES", "whether the panels share their axes"),
    one("Empty", "EMPTY", "what becomes of a panel without a value"),
];

/// A layer's rows with one for every aesthetic of the format, so none has to be added here.
static WITH_AESTHETICS: LazyLock<Vec<RowForm>> = LazyLock::new(|| {
    let fixed = LAYER.iter().map(|r| one(r.key, r.value, r.about));
    let columns = schema::aesthetics().map(|aesthetic| {
        let key: &'static str = Box::leak(label(aesthetic).into_boxed_str());
        one(key, "COLUMN", "")
    });
    fixed.chain(columns).collect()
});

/// The rows a section takes.
pub(super) fn rows_of(section: PlotHeading) -> &'static [RowForm] {
    match section {
        PlotHeading::Plot => PLOT,
        PlotHeading::Table => TABLE,
        PlotHeading::Layer => &WITH_AESTHETICS,
        PlotHeading::FacetWrap => WRAP,
        PlotHeading::FacetGrid => GRID,
    }
}

const INTRODUCTION: &str = "
## Figures

A document begins with `Plot \"TITLE\"` in place of `Model NAME` where it is a figure. It has these
sections and none of a model's. `TEXT` is in quotes, `COLUMN` and `LAYER` are names of the document,
and `ROLE`, `GEOMETRY`, `SCALES` and `EMPTY` are the words listed below the tables. A value in
parentheses or braces takes every field of the figure format by its own name;
`schemas/plot-spec-v1alpha2.schema.json` lists them.
";

/// The part of the reference page about figures.
pub(crate) fn page() -> String {
    let mut out = String::from(INTRODUCTION);
    for section in PlotHeading::ALL {
        let title = match section {
            PlotHeading::Plot => "Plot \"TITLE\"",
            PlotHeading::Table => "Table NAME",
            PlotHeading::Layer => "Layer NAME from TABLE",
            PlotHeading::FacetWrap | PlotHeading::FacetGrid => Heading::Plot(section).words(),
        };
        out.push_str(&format!("\n### `{title}`\n\n| Row | |\n| --- | --- |\n"));
        let rows = match section {
            PlotHeading::Layer => LAYER,
            other => rows_of(other),
        };
        for row in rows {
            let again = if row.repeats { "; may be repeated" } else { "" };
            let (key, value, about) = (row.key, row.value, row.about);
            out.push_str(&format!("| `{key} = {value}` | {about}{again} |\n"));
        }
    }
    let words = |schema| {
        let all = schema::words(schema).into_iter();
        let all = all.map(|w| format!("`{}`", spelled(w)));
        all.collect::<Vec<_>>().join(", ")
    };
    let columns = schema::aesthetics().map(|a| format!("`{}`", label(a)));
    out.push_str(&format!(
        "\nA layer names its columns by {}, each `= COLUMN`.\n",
        columns.collect::<Vec<_>>().join(", ")
    ));
    for (what, schema) in [
        ("`ROLE` of a layer", schema::of_layer("role")),
        ("`ROLE` of a column", schema::of_column("role")),
        ("`SCALES`", schema::of_facet("wrap", "scales")),
        ("`EMPTY`", schema::of_facet("wrap", "empty")),
    ] {
        out.push_str(&format!("\n- {what}: {}.", words(schema)));
    }
    out.push_str("\n\n### What a table reads from a fit\n\n| `Rows` | One row is | Columns |\n| --- | --- | --- |\n");
    for table in REPORTS {
        let columns = table.columns.iter().map(|(name, _)| format!("`{name}`"));
        out.push_str(&format!(
            "| `{}` | {} | {} |\n",
            table.spelled("INPUT"),
            table.about,
            columns.collect::<Vec<_>>().join(", ")
        ));
    }
    out.push_str("\n### Geometries\n\nEach with the columns it needs and a whole document.\n");
    for example in EXAMPLES {
        let needs = required_aesthetics(&example.geometry).iter();
        let needs: Vec<String> = needs.map(|a| format!("`{}`", label(a))).collect();
        let needs = match (needs.is_empty(), example.also.is_empty()) {
            (true, _) => example.also.to_string(),
            (false, true) => format!("needs {}", needs.join(", ")),
            (false, false) => format!("needs {}, {}", needs.join(", "), example.also),
        };
        out.push_str(&format!(
            "\n#### `{}`\n\nDraws {}; {needs}.\n\n```text\n{}```\n",
            spelled(example.geometry.name()),
            example.about,
            example.text
        ));
    }
    out
}
