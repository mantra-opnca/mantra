//! The text renderings of a model map: 7-bit ASCII and Unicode. A matrix that fits the width is
//! printed whole; a wider one in tiles of whole columns in matrix order, each naming its
//! neighbours (issue #334); one whose single column does not fit as a coordinate list. The
//! ledgers are the same at every width, and no relation is dropped.

use std::fmt::Write as _;
use std::ops::Range;

use super::{MapAnnotation, ModelMap};

/// The characters a text rendering may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Charset {
    /// 7-bit ASCII only.
    Ascii,
    Unicode,
}

pub(crate) struct Glyphs {
    pub(crate) arrow: &'static str,
    pub(crate) empty: &'static str,
    pub(crate) bar: &'static str,
    pub(crate) rule: char,
}

impl Charset {
    pub(crate) fn glyphs(self) -> Glyphs {
        match self {
            Self::Ascii => Glyphs {
                arrow: "->",
                empty: ".",
                bar: "|",
                rule: '-',
            },
            Self::Unicode => Glyphs {
                arrow: "\u{2192}",
                empty: "\u{b7}",
                bar: "\u{2502}",
                rule: '\u{2500}',
            },
        }
    }

    /// The text as this charset may print it: ASCII escapes every other character.
    pub(crate) fn text(self, text: &str) -> String {
        match self {
            Self::Unicode => text.to_string(),
            Self::Ascii => text
                .chars()
                .map(|c| {
                    if c.is_ascii() {
                        c.to_string()
                    } else {
                        format!("\\u{{{:x}}}", c as u32)
                    }
                })
                .collect(),
        }
    }
}

fn width_of(text: &str) -> usize {
    text.chars().count()
}

fn pad(text: &str, width: usize) -> String {
    let mut out = text.to_string();
    for _ in width_of(text)..width {
        out.push(' ');
    }
    out
}

/// A square or rectangular matrix to print: row labels, column headers and the text of each
/// cell (empty where nothing is there).
struct Grid {
    rows: Vec<String>,
    columns: Vec<String>,
    /// How a coordinate list names each column.
    names: Vec<String>,
    cells: Vec<Vec<String>>,
}

impl Grid {
    fn column_widths(&self) -> Vec<usize> {
        (0..self.columns.len())
            .map(|c| {
                self.cells
                    .iter()
                    .map(|row| width_of(&row[c]))
                    .max()
                    .unwrap_or(0)
                    .max(width_of(&self.columns[c]))
            })
            .collect()
    }

    fn label_width(&self) -> usize {
        self.rows.iter().map(|l| width_of(l)).max().unwrap_or(0)
    }

    /// The lines of the columns `band`, keeping the rows `keep` says to.
    fn lines(&self, band: Range<usize>, glyphs: &Glyphs, keep: &[bool]) -> Vec<String> {
        let widths = self.column_widths();
        let label_width = self.label_width();
        let mut lines = Vec::new();
        let mut header = format!("{} {}", pad("", label_width), glyphs.bar);
        for c in band.clone() {
            let _ = write!(header, " {}", pad(&self.columns[c], widths[c]));
        }
        let rule: String = std::iter::repeat_n(glyphs.rule, width_of(header.trim_end())).collect();
        lines.push(header.trim_end().to_string());
        lines.push(rule);
        for (r, label) in self.rows.iter().enumerate() {
            if !keep[r] {
                continue;
            }
            let mut line = format!("{} {}", pad(label, label_width), glyphs.bar);
            for c in band.clone() {
                let cell = &self.cells[r][c];
                let shown = if cell.is_empty() { glyphs.empty } else { cell };
                let _ = write!(line, " {}", pad(shown, widths[c]));
            }
            lines.push(line.trim_end().to_string());
        }
        lines
    }

    /// Bands of whole columns, each fitting `width` beside the row labels, in column order; `None`
    /// where a single column does not fit.
    fn bands(&self, width: usize) -> Option<Vec<Range<usize>>> {
        let widths = self.column_widths();
        let prefix = self.label_width() + 2;
        let mut bands = Vec::new();
        let mut start = 0;
        let mut used = prefix;
        for (c, w) in widths.iter().enumerate() {
            let cost = 1 + w;
            if prefix + cost > width {
                return None;
            }
            if used + cost > width {
                bands.push(start..c);
                start = c;
                used = prefix;
            }
            used += cost;
        }
        bands.push(start..widths.len());
        Some(bands)
    }
}

fn columns(rows: &[Vec<String>], out: &mut String) {
    let count = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..count)
        .map(|c| {
            rows.iter()
                .map(|r| r.get(c).map_or(0, |s| width_of(s)))
                .max()
                .unwrap_or(0)
        })
        .collect();
    for row in rows {
        let mut line = String::from(" ");
        for (c, text) in row.iter().enumerate() {
            line.push(' ');
            if c + 1 == row.len() {
                line.push_str(text);
            } else {
                line.push_str(&pad(text, widths[c]));
                line.push(' ');
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
}

/// Prints `grid` whole where it fits `width`, else in tiles of whole columns, else as a coordinate
/// list of its filled cells. A diagonal cell is content of the tile that holds its column.
fn print_grid(grid: &Grid, what: &str, width: usize, charset: Charset, out: &mut String) {
    let glyphs = charset.glyphs();
    let every = vec![true; grid.rows.len()];
    let whole = grid.lines(0..grid.columns.len(), &glyphs, &every);
    if whole.iter().all(|line| width_of(line) <= width) {
        for line in whole {
            out.push_str(&line);
            out.push('\n');
        }
        return;
    }
    if let Some(bands) = grid.bands(width).filter(|bands| bands.len() > 1) {
        let _ = writeln!(
            out,
            "the {what} is wider than {width} columns; it is printed in {} tiles of whole columns, in \
matrix order (a row with nothing in a tile's columns is left out of it):",
            bands.len()
        );
        let span = |band: &Range<usize>| format!("columns {}-{}", band.start + 1, band.end);
        for (t, band) in bands.iter().enumerate() {
            let mut neighbours = Vec::new();
            if t > 0 {
                neighbours.push(format!("previous: tile {}, {}", t, span(&bands[t - 1])));
            }
            if t + 1 < bands.len() {
                neighbours.push(format!("next: tile {}, {}", t + 2, span(&bands[t + 1])));
            }
            out.push('\n');
            let _ = writeln!(
                out,
                "tile {} of {}: {} ({})",
                t + 1,
                bands.len(),
                span(band),
                neighbours.join("; ")
            );
            let keep: Vec<bool> = (0..grid.rows.len())
                .map(|r| band.clone().any(|c| !grid.cells[r][c].is_empty()))
                .collect();
            for line in grid.lines(band.clone(), &glyphs, &keep) {
                out.push_str(&line);
                out.push('\n');
            }
            let left_out = keep.iter().filter(|k| !**k).count();
            if left_out > 0 {
                let _ = writeln!(out, "({left_out} rows have nothing in these columns)");
            }
        }
        return;
    }
    let _ = writeln!(
        out,
        "the {what} is wider than {width} columns; the same cells as a coordinate list:"
    );
    let mut rows = Vec::new();
    for (r, label) in grid.rows.iter().enumerate() {
        for (c, cell) in grid.cells[r].iter().enumerate() {
            let diagonal = grid.rows.len() == grid.columns.len() && r == c;
            if cell.is_empty() || diagonal {
                continue;
            }
            rows.push(vec![
                format!("{} {} {}:", label.trim_start(), glyphs.arrow, grid.names[c]),
                cell.clone(),
            ]);
        }
    }
    columns(&rows, out);
}

fn annotation_line(charset: Charset, annotation: &MapAnnotation) -> String {
    charset.text(&format!("{}: {}", annotation.code, annotation.text))
}

/// The text view: the matrix where it fits in `width` columns, in tiles of whole columns where
/// one column does, and the same relations as a coordinate list where not even that fits; then
/// the node ledger, the relation ledger, the dependency matrix and its ledger where the map
/// carries one, and what is not drawn. No relation is dropped at any width.
pub fn render(map: &ModelMap, charset: Charset, width: usize) -> String {
    let glyphs = charset.glyphs();
    let label = |node: &str| -> String {
        let index = map.index_of(node).expect("a relation names a node");
        format!("{} {}", index + 1, charset.text(&map.nodes[index].label))
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "model map {} ({}, {} profile)",
        charset.text(&map.scientific_model),
        map.schema_version,
        map.profile
    );
    let _ = writeln!(
        out,
        "component {}: {}",
        charset.text(&map.component),
        map.component_kind
    );
    let _ = writeln!(
        out,
        "row {} column: the row's node is the source, the column's node the target",
        glyphs.arrow
    );
    out.push('\n');
    let n = map.nodes.len();
    let cells = map.cells();
    let grid = Grid {
        rows: map
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| format!("{:>2} {}", i + 1, charset.text(&node.label)))
            .collect(),
        columns: (1..=n).map(|c| c.to_string()).collect(),
        names: map
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| format!("{} {}", i + 1, charset.text(&node.label)))
            .collect(),
        cells: (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| {
                        if r == c {
                            format!("[{}]", map.nodes[r].role.letter())
                        } else {
                            cells
                                .get(&(r, c))
                                .map_or_else(String::new, |ids| ids.join(","))
                        }
                    })
                    .collect()
            })
            .collect(),
    };
    print_grid(&grid, "matrix", width, charset, &mut out);

    out.push_str("\nnodes:\n");
    let mut rows = Vec::new();
    for (index, node) in map.nodes.iter().enumerate() {
        let mut text = node.id.clone();
        if let Some(unit) = &node.unit {
            let _ = write!(text, " [{unit}]");
        }
        let mut lines = node
            .details
            .iter()
            .map(|d| charset.text(d))
            .chain(node.annotations.iter().map(|a| annotation_line(charset, a)));
        rows.push(vec![
            (index + 1).to_string(),
            format!("[{}]", node.role.letter()),
            charset.text(&text),
            lines.next().unwrap_or_default(),
        ]);
        for line in lines {
            rows.push(vec![String::new(), String::new(), String::new(), line]);
        }
    }
    columns(&rows, &mut out);
    out.push_str("\nrelations:\n");
    let mut rows = Vec::new();
    for relation in &map.relations {
        rows.push(vec![
            relation.display_id.clone(),
            relation.kind.name().to_string(),
            format!(
                "{} {} {}",
                label(&relation.source),
                glyphs.arrow,
                label(&relation.target)
            ),
            charset.text(relation.equation.as_deref().unwrap_or("")),
        ]);
        for line in relation.details.iter().map(|d| charset.text(d)).chain(
            relation
                .annotations
                .iter()
                .map(|a| annotation_line(charset, a)),
        ) {
            rows.push(vec![String::new(), String::new(), String::new(), line]);
        }
    }
    columns(&rows, &mut out);

    if let Some(profile) = &map.dependencies {
        let consumer_label = |id: &str| -> String {
            match map.index_of(id) {
                Some(index) => (index + 1).to_string(),
                None => map
                    .relations
                    .iter()
                    .find(|r| r.id == id)
                    .map(|r| r.display_id.clone())
                    .expect("a consumer is a node or a relation"),
            }
        };
        let _ = writeln!(
            out,
            "\ndependencies (row {} column: the row's input is read by the column's node, by \
number, or relation, by display id):",
            glyphs.arrow
        );
        out.push('\n');
        let grid = Grid {
            rows: profile
                .inputs
                .iter()
                .enumerate()
                .map(|(i, input)| format!("{:>2} {}", i + 1, charset.text(&input.label)))
                .collect(),
            columns: profile
                .consumers
                .iter()
                .map(|c| consumer_label(c))
                .collect(),
            names: profile
                .consumers
                .iter()
                .map(|c| consumer_label(c))
                .collect(),
            cells: profile
                .inputs
                .iter()
                .map(|input| {
                    profile
                        .consumers
                        .iter()
                        .map(|consumer| {
                            if profile
                                .reads
                                .iter()
                                .any(|r| r.input == input.id && r.consumer == *consumer)
                            {
                                "x".to_string()
                            } else {
                                String::new()
                            }
                        })
                        .collect()
                })
                .collect(),
        };
        print_grid(&grid, "dependency matrix", width, charset, &mut out);
        out.push_str("\ninputs:\n");
        let mut rows = Vec::new();
        for (index, input) in profile.inputs.iter().enumerate() {
            let mut details = input.details.iter();
            rows.push(vec![
                (index + 1).to_string(),
                format!("[{}]", input.role.letter()),
                charset.text(&input.id),
                charset.text(details.next().map_or("", String::as_str)),
            ]);
            for detail in details {
                rows.push(vec![
                    String::new(),
                    String::new(),
                    String::new(),
                    charset.text(detail),
                ]);
            }
        }
        columns(&rows, &mut out);
        out.push_str("\nreads:\n");
        let rows: Vec<Vec<String>> = profile
            .reads
            .iter()
            .map(|read| {
                let index = profile
                    .inputs
                    .iter()
                    .position(|i| i.id == read.input)
                    .expect("a read names an input");
                vec![
                    format!(
                        "{} {} {} {}",
                        index + 1,
                        charset.text(&profile.inputs[index].label),
                        glyphs.arrow,
                        consumer_label(&read.consumer)
                    ),
                    charset.text(&read.consumer),
                    if read.via.is_empty() {
                        "direct".to_string()
                    } else {
                        charset.text(&format!("via {}", read.via.join(", ")))
                    },
                ]
            })
            .collect();
        columns(&rows, &mut out);
    }

    out.push_str("\nnot drawn:\n");
    let rows: Vec<Vec<String>> = map
        .omissions
        .iter()
        .map(|omission| vec![omission.code.clone(), charset.text(&omission.reason)])
        .collect();
    columns(&rows, &mut out);
    out
}
