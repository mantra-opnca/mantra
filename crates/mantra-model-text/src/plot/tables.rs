//! The tables of a figure: values written in the document, a CSV file's columns, or the rows of a
//! fit's report. A cell is never changed: one that cannot be read is an error with its place.

use std::collections::BTreeSet;

use mantra_plot_spec::{bytes_digest, Column, ColumnRole, ColumnValues, DataTable, SourceRef};

use super::read::{items, listed, Reader};
use super::reports::ReportTable;
use super::{schema, CellKind, Cells, PlotHost, Section, REPORTS};
use crate::diagnostic::{Diagnostic, Range};
use crate::syntax::{commas, trim};
use crate::vocabulary::{nearest, normal};

/// How many bad cells of one file are listed.
const BAD_CELLS: usize = 5;

/// What a column holds.
#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Number,
    Text,
    /// Its levels, or none where they are the values' own, as they are met.
    Category(Option<Vec<String>>),
}

/// The values of a column as they were read, before a category's are coded.
enum Values {
    Number(Vec<Option<f64>>),
    Text(Vec<Option<String>>),
}

pub(super) struct ColumnDraft {
    pub name: String,
    pub range: Range,
    /// The column's name alone, for a finding about it.
    at: Range,
    kind: Kind,
    /// The values, where the document has them.
    values: Option<Values>,
    role: ColumnRole,
    unit: Option<String>,
}

enum Source {
    Document,
    Csv {
        path: String,
        at: Range,
    },
    Fit {
        input: String,
        table: &'static ReportTable,
        at: Range,
    },
}

pub(super) struct TableDraft {
    pub id: String,
    pub heading: Range,
    pub columns: Vec<ColumnDraft>,
    source: Source,
    missing: Vec<String>,
    /// Whether it could not be read whole, so nothing it lacks is the figure's fault.
    broken: bool,
    /// Whether it reads a fit that was not given.
    pub waiting: bool,
    /// What the report it reads says it could not compute.
    said: Vec<String>,
}

impl ColumnDraft {
    pub fn is_number(&self) -> bool {
        self.kind == Kind::Number
    }

    /// The column with its values.
    fn made(&self, values: Values) -> Result<Column, String> {
        let values = match (values, &self.kind) {
            (Values::Number(data), _) => ColumnValues::Number { data },
            (Values::Text(data), Kind::Category(levels)) => {
                let levels = levels.clone().unwrap_or_else(|| {
                    super::distinct([ColumnValues::Text { data: data.clone() }].iter())
                });
                let code = |value: Option<String>| match value {
                    None => Ok(None),
                    Some(v) => match levels.iter().position(|l| *l == v) {
                        Some(code) => Ok(Some(code as u32)),
                        None => Err(format!(
                            "`{v}` is not one of the levels of `{}`: {}",
                            self.name,
                            listed(levels.iter().map(String::as_str))
                        )),
                    },
                };
                let codes = data.into_iter().map(code).collect::<Result<_, _>>()?;
                ColumnValues::Category { levels, codes }
            }
            (Values::Text(data), _) => ColumnValues::Text { data },
        };
        Ok(Column {
            name: self.name.clone(),
            role: self.role,
            unit: self.unit.clone(),
            values,
        })
    }

    /// No values at all, of its kind.
    fn empty(&self) -> Values {
        match self.kind {
            Kind::Number => Values::Number(Vec::new()),
            _ => Values::Text(Vec::new()),
        }
    }
}

impl TableDraft {
    /// The file it is read from.
    pub fn file(&self) -> Option<String> {
        match &self.source {
            Source::Csv { path, .. } => Some(path.clone()),
            _ => None,
        }
    }

    pub fn reads(&self, name: &str) -> bool {
        matches!(&self.source, Source::Fit { input, .. } if input == name)
    }

    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// What is printed with the figure about `made`, this table with its values: what its report
    /// could not compute, and how many rows have none of a column `read` by a layer.
    pub fn notes(&self, made: &DataTable, read: &BTreeSet<&str>) -> Vec<String> {
        let Source::Fit { input, table, .. } = &self.source else {
            return Vec::new();
        };
        let rows = made.rows();
        let without = made.columns.iter().filter_map(|column| {
            let n = (0..rows).filter(|r| {
                let values = &column.values;
                values.number_at(*r).is_none() && values.text_at(*r).is_none()
            });
            let n = n.count();
            (n > 0 && read.contains(column.name.as_str())).then(|| {
                let from = table.spelled(input);
                format!("{n} of {rows} rows of {from} have no {}", column.name)
            })
        });
        let mut out: Vec<String> = without.collect();
        out.extend(self.said.iter().cloned());
        out
    }

    /// The table with its values; empty where they cannot be read, which is reported.
    pub fn load(
        &mut self,
        reader: &mut Reader,
        host: &dyn PlotHost,
        sources: &mut Vec<SourceRef>,
    ) -> DataTable {
        let count = self.columns.len();
        let read: Option<Vec<Values>> = match &self.source {
            Source::Document => {
                let values = self.columns.iter_mut().map(|c| c.values.take());
                values.collect::<Option<Vec<_>>>()
            }
            Source::Csv { path, at } => match host.file(path) {
                Err(message) => {
                    reader.error("csv", *at, message);
                    None
                }
                Ok(bytes) => {
                    let source = SourceRef {
                        kind: "csv".into(),
                        id: Some(path.clone()),
                        digest: Some(bytes_digest(&bytes)),
                    };
                    if !sources.contains(&source) {
                        sources.push(source);
                    }
                    self.csv(reader, &bytes, path, *at)
                }
            },
            Source::Fit { input, table, at } => {
                if self.broken {
                    None
                } else {
                    match host.input(input) {
                        // Said at the input itself.
                        None | Some(Err(_)) => {
                            self.waiting = true;
                            None
                        }
                        Some(Ok(_)) => match host.rows(input, table) {
                            Err(message) => {
                                let message = format!("{}: {message}", table.spelled(input));
                                reader.error("report", *at, message);
                                None
                            }
                            Ok(rows) => {
                                if !sources.contains(&rows.source) {
                                    sources.push(rows.source);
                                }
                                self.said = rows.notes;
                                let taken = self.columns.iter().map(|c| {
                                    Some(match rows.columns.get(&c.name)? {
                                        Cells::Number(v) => Values::Number(v.clone()),
                                        Cells::Text(v) => Values::Text(v.clone()),
                                    })
                                });
                                taken.collect()
                            }
                        },
                    }
                }
            }
        };
        let read = read.filter(|r| r.len() == count);
        self.broken |= read.is_none() && !self.waiting;
        let values = match read {
            Some(values) => values,
            None => self.columns.iter().map(ColumnDraft::empty).collect(),
        };
        let mut out = DataTable::new(&self.id);
        for (column, values) in self.columns.iter().zip(values) {
            match column.made(values) {
                Ok(column) => out.columns.push(column),
                Err(message) => {
                    reader.error("column", column.range, message);
                    self.broken = true;
                    out.columns.extend(column.made(column.empty()));
                }
            }
        }
        out
    }

    /// The declared columns of a CSV file, by exact header.
    fn csv(&self, reader: &mut Reader, bytes: &[u8], path: &str, at: Range) -> Option<Vec<Values>> {
        let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
        let mut file = csv::ReaderBuilder::new().from_reader(bytes);
        let headers = match file.headers() {
            Ok(headers) => headers.clone(),
            Err(e) => {
                reader.error("csv", at, format!("{path}: {e}"));
                return None;
            }
        };
        let mut places = Vec::new();
        for column in &self.columns {
            let found: Vec<usize> = headers
                .iter()
                .enumerate()
                .filter(|(_, h)| *h == column.name)
                .map(|(i, _)| i)
                .collect();
            let problem = match found.as_slice() {
                [one] => {
                    places.push(*one);
                    continue;
                }
                [] => format!(
                    "{path} has no column `{}`; its header is {}",
                    column.name,
                    listed(headers.iter())
                ),
                several => format!(
                    "{path} has {} columns `{}`, and nothing says which is meant",
                    several.len(),
                    column.name
                ),
            };
            let mut d = Diagnostic::error("csv", column.at, problem);
            if found.is_empty() {
                for near in nearest(&column.name, headers.iter()) {
                    d = d.suggest(column.at, crate::vocabulary::quoted(&near));
                }
            }
            reader.report(d);
        }
        if places.len() != self.columns.len() {
            return None;
        }
        let mut out: Vec<Values> = self.columns.iter().map(ColumnDraft::empty).collect();
        let mut bad = vec![0usize; self.columns.len()];
        let mut record = csv::StringRecord::new();
        loop {
            match file.read_record(&mut record) {
                Ok(false) => break,
                Ok(true) => {}
                Err(e) => {
                    reader.error("csv", at, format!("{path}: {e}"));
                    return None;
                }
            }
            let line = record.position().map_or(0, csv::Position::line);
            for (c, column) in self.columns.iter().enumerate() {
                let cell = record.get(places[c]).unwrap_or_default();
                let missing = self.missing.iter().any(|m| m == cell);
                let problem = match &mut out[c] {
                    Values::Number(data) => {
                        let number = cell.trim().parse::<f64>().ok().filter(|v| v.is_finite());
                        data.push(number.filter(|_| !missing));
                        (!missing && number.is_none()).then_some("no number")
                    }
                    Values::Text(data) => {
                        data.push((!missing).then(|| cell.to_string()));
                        (!missing && cell.is_empty()).then_some("empty")
                    }
                };
                let Some(problem) = problem else { continue };
                bad[c] += 1;
                if bad[c] <= BAD_CELLS {
                    let code = serde_json::Value::String(cell.into());
                    reader.error(
                        "csv",
                        column.at,
                        format!(
                            "{path}, line {line}, column `{}`: {code} is {problem}; where it means \
                             that there is no value, say so with `Missing = {code}`",
                            column.name
                        ),
                    );
                }
            }
        }
        for (column, bad) in self.columns.iter().zip(&bad) {
            if *bad > BAD_CELLS {
                let more = bad - BAD_CELLS;
                let message = format!(
                    "{path}, column `{}`: {more} more cells like these",
                    column.name
                );
                reader.error("csv", column.at, message);
            }
        }
        bad.iter().all(|n| *n == 0).then_some(out)
    }
}

impl Reader<'_> {
    /// The rows of a table.
    pub fn table(
        &mut self,
        id: String,
        section: &Section<'_>,
        inputs: &[(String, Range)],
    ) -> TableDraft {
        let before = self.diagnostics.len();
        let mut columns = Vec::new();
        let mut missing: Option<(Vec<String>, Range)> = None;
        let mut source: Option<(Source, Range)> = None;
        let mut unread = false;
        for row in self.rows(section) {
            let at = row.value;
            let found = match normal(row.form.key).as_str() {
                "csv" => self.name(at).map(|path| Source::Csv { path, at }),
                "rows" => self.report_rows(at, inputs),
                "missing" => {
                    let codes = items(self.clean, at);
                    let codes = codes.into_iter().filter_map(|c| self.name(c)).collect();
                    missing = Some((codes, row.key));
                    continue;
                }
                _ => {
                    let name = row.name.expect("a column has a name");
                    let key = Range::new(row.key.start, row.row.range.end);
                    columns.extend(self.column(name, key, row.key, at));
                    continue;
                }
            };
            if let Some((_, first)) = &source {
                self.report(
                    Diagnostic::error("column", row.key, "a table has one source")
                        .related(*first, "the first is here"),
                );
            } else if let Some(found) = found {
                source = Some((found, row.key));
            } else {
                unread = true;
            }
        }
        let heading = section.heading.range;
        if columns.is_empty() && self.diagnostics.len() == before {
            let message = format!("the table `{id}` has no column: `Column NAME = number`");
            self.error("missing_field", heading, message);
        }
        let source = source.map_or(Source::Document, |(s, _)| s);
        if let (Some((_, key)), false) = (&missing, matches!(source, Source::Csv { .. })) {
            let message = "`Missing` is the text a CSV file writes for no value; in the document write `missing` itself";
            self.error("column", *key, message);
        }
        if !unread {
            self.agree(&source, &columns);
        }
        TableDraft {
            id,
            heading,
            columns,
            source,
            missing: missing.map(|(codes, _)| codes).unwrap_or_default(),
            broken: self.diagnostics.len() > before,
            waiting: false,
            said: Vec::new(),
        }
    }

    /// Whether the columns are those their source gives.
    fn agree(&mut self, source: &Source, columns: &[ColumnDraft]) {
        if let Source::Document = source {
            let mut first: Option<(usize, &ColumnDraft)> = None;
            for column in columns {
                let Some(values) = &column.values else {
                    let message = format!(
                        "`{}` has no values: write them, `number(1, 2)`, or name a file, `CSV = \"...\"`",
                        column.name
                    );
                    self.error("column", column.range, message);
                    continue;
                };
                let n = match values {
                    Values::Number(v) => v.len(),
                    Values::Text(v) => v.len(),
                };
                match first {
                    None => first = Some((n, column)),
                    Some((m, other)) if m != n => self.report(
                        Diagnostic::error(
                            "column",
                            column.range,
                            format!(
                                "`{}` has {n} values and `{}` has {m}: the columns of a table are of one length",
                                column.name, other.name
                            ),
                        )
                        .related(other.range, format!("{m} values here")),
                    ),
                    Some(_) => {}
                }
            }
            return;
        }
        for column in columns {
            if column.values.is_some() {
                let message = format!(
                    "`{}` has values of its own, and the table is read from elsewhere",
                    column.name
                );
                self.error("column", column.range, message);
            }
            let Source::Fit { input, table, .. } = source else {
                continue;
            };
            match table.column(&column.name) {
                None => {
                    let known = table.columns.iter().map(|(name, _)| *name);
                    let message = format!(
                        "{} has no column `{}`; it has {}",
                        table.spelled(input),
                        column.name,
                        listed(known.clone())
                    );
                    let mut d = Diagnostic::error("undeclared_name", column.at, message);
                    for near in nearest(&column.name, known) {
                        d = d.suggest(column.at, near);
                    }
                    self.report(d);
                }
                Some(kind) => {
                    if (kind == CellKind::Number) != column.is_number() {
                        let is = if column.is_number() {
                            "text"
                        } else {
                            "a number"
                        };
                        let message =
                            format!("`{}` is {is} in {}", column.name, table.spelled(input));
                        self.error("column", column.range, message);
                    }
                }
            }
        }
    }

    /// `diagnostics(run).eta_shrinkage`
    fn report_rows(&mut self, at: Range, inputs: &[(String, Range)]) -> Option<Source> {
        let text = self.text(at);
        let parts = text.split_once('(').and_then(|(report, rest)| {
            let (input, rows) = rest.split_once(')')?;
            Some((
                report.trim(),
                input.trim(),
                rows.trim().strip_prefix('.')?.trim(),
            ))
        });
        let known = || {
            let all = REPORTS.iter().map(|t| t.spelled("run"));
            all.collect::<Vec<_>>().join(", ")
        };
        let Some((report, input, rows)) = parts else {
            let message = format!(
                "the rows of a fit are written `REPORT(INPUT).ROWS`: {}",
                known()
            );
            self.error("unreadable", at, message);
            return None;
        };
        let Some(table) = ReportTable::find(report, rows) else {
            let message = format!("a figure does not read `{text}`; it reads {}", known());
            self.error("unknown_word", at, message);
            return None;
        };
        let start = at.start + text.find('(').expect("it was split there") + 1;
        let place = trim(self.clean, Range::new(start, at.start + text.find(')')?));
        let input = if input.starts_with('"') {
            self.name(place)?
        } else {
            input.to_string()
        };
        if !inputs.iter().any(|(name, _)| *name == input) {
            let message = format!(
                "the figure has no input `{input}`: `Input {input} = fit bundle`, under `Plot`"
            );
            self.error("undeclared_name", place, message);
            return None;
        }
        Some(Source::Fit { input, table, at })
    }

    /// `number(1, 2), unit = "h", role = subject`
    fn column(&mut self, name: String, row: Range, key: Range, at: Range) -> Option<ColumnDraft> {
        let pieces = commas(self.clean, at);
        let first = pieces[0];
        let text = self.text(first);
        let open = text.find('(');
        let word = normal(&text[..open.unwrap_or(text.len())]);
        let inside = open.map(|open| {
            let end = first.end - usize::from(text.ends_with(')'));
            trim(
                self.clean,
                Range::new(first.start + open + 1, end.max(first.start + open + 1)),
            )
        });
        let (kind, values) = match word.as_str() {
            "number" => {
                let values = match inside {
                    Some(inside) => Some(Values::Number(self.numbers(inside)?)),
                    None => None,
                };
                (Kind::Number, values)
            }
            "text" => {
                let values = match inside {
                    Some(inside) => Some(Values::Text(self.texts(inside)?)),
                    None => None,
                };
                (Kind::Text, values)
            }
            "category" => self.category(first, inside)?,
            _ => {
                let message = format!(
                    "`{text}` is no kind of column: `number`, `text` or `category(levels = ...)`, each with values in the document as `number(1, 2)`"
                );
                self.error("unknown_word", first, message);
                return None;
            }
        };
        let mut role = ColumnRole::default();
        let mut unit = None;
        for piece in &pieces[1..] {
            match self.argument(*piece) {
                Some((key, value)) if key == "unit" => unit = self.name(value),
                Some((key, value)) if key == "role" => {
                    role = self.value(schema::of_column("role"), value)?;
                }
                _ => {
                    let message = "after its kind a column takes `unit = \"...\"` and `role = ...`";
                    self.error("unreadable", *piece, message);
                    return None;
                }
            }
        }
        // The name itself, after the word `Column`.
        let word = self.text(key).find(char::is_whitespace).unwrap_or(0);
        Some(ColumnDraft {
            name,
            range: row,
            at: trim(self.clean, Range::new(key.start + word, key.end)),
            kind,
            values,
            role,
            unit,
        })
    }

    /// `KEY = VALUE` inside a value.
    fn argument(&self, piece: Range) -> Option<(String, Range)> {
        let text = self.text(piece);
        let at = text.find('=')?;
        let value = trim(self.clean, Range::new(piece.start + at + 1, piece.end));
        (value.start < value.end).then(|| (normal(&text[..at]), value))
    }

    /// `category(levels = ["low", "high"], values = ["low", missing])`
    fn category(&mut self, whole: Range, inside: Option<Range>) -> Option<(Kind, Option<Values>)> {
        let (mut levels, mut values) = (None, None);
        let inside = inside.filter(|i| i.start < i.end);
        for piece in inside.map(|i| commas(self.clean, i)).unwrap_or_default() {
            match self.argument(piece) {
                Some((key, at)) if key == "levels" => {
                    levels = Some(if normal(self.text(at)) == "from table" {
                        None
                    } else {
                        let all = items(self.clean, at).into_iter();
                        Some(all.map(|l| self.name(l)).collect::<Option<Vec<_>>>()?)
                    });
                }
                Some((key, at)) if key == "values" => {
                    values = Some(Values::Text(self.texts(at)?));
                }
                _ => {
                    let message = "a category takes `levels = [\"...\", \"...\"]`, or `levels = from table`, and in the document `values = [...]`";
                    self.error("unreadable", piece, message);
                    return None;
                }
            }
        }
        let Some(levels) = levels else {
            let message = "a category says its levels in order: `category(levels = [\"low\", \"high\"])`, or `levels = from table` for the order they are met in";
            self.error("missing_field", whole, message);
            return None;
        };
        Some((Kind::Category(levels), values))
    }

    fn is_missing(&self, at: Range) -> bool {
        self.text(at).eq_ignore_ascii_case("missing")
    }

    fn numbers(&mut self, inside: Range) -> Option<Vec<Option<f64>>> {
        let mut out = Vec::new();
        let mut good = true;
        for at in items(self.clean, inside) {
            if self.is_missing(at) {
                out.push(None);
                continue;
            }
            let text = self.text(at);
            match text.parse::<f64>().ok().filter(|v| v.is_finite()) {
                Some(value) => out.push(Some(value)),
                None => {
                    let message =
                        format!("`{text}` is no number; a value that is not there is `missing`");
                    self.error("not_a_number", at, message);
                    good = false;
                }
            }
        }
        good.then_some(out)
    }

    fn texts(&mut self, inside: Range) -> Option<Vec<Option<String>>> {
        let all = items(self.clean, inside).into_iter();
        let all: Vec<Option<Option<String>>> = all
            .map(|at| match self.is_missing(at) {
                true => Some(None),
                false => self.name(at).map(Some),
            })
            .collect();
        all.into_iter().collect()
    }
}
