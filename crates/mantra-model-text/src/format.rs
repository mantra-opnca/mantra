//! A document laid out again: source to source, never through the package.
//!
//! Only space moves. A row the reader could not finish, or one with a comment between its lines,
//! is left as written and reported in [`Formatted::kept`]. Formatting a formatted document
//! changes nothing.

use std::collections::BTreeMap;

use crate::builds::Host;
use crate::diagnostic::Range;
use crate::extension::{self, Part};
use crate::syntax::{
    commas, group_text, is_group_row, is_keyword_row, read, unit_end, Document, HeadingLine, Item,
    Row,
};
use crate::vocabulary::{normal, Heading, PlotHeading};

/// The columns a line may take before it is broken.
const WIDTH: usize = 88;
/// How far a row stands under its heading.
const INDENT: &str = "    ";
/// The rows under a sub-heading.
const GROUPED: &str = "        ";

/// A document laid out again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Formatted {
    pub text: String,
    /// The rows left as they were written.
    pub kept: Vec<Range>,
}

/// What a token is, as far as the space around it depends on that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A name, a number or a string.
    Operand,
    /// `[mg/L]`, never broken or spaced inside.
    Unit,
    Open,
    Close,
    Comma,
    /// `+ - * / ^ =` between two operands.
    Operator,
    /// A sign before its operand.
    Sign,
    /// Anything else, whose spacing is kept.
    Other,
}

/// A piece of a value that is never broken.
#[derive(Debug, Clone, Copy)]
struct Token<'s> {
    text: &'s str,
    kind: Kind,
    /// Whether space came before it in the source.
    spaced: bool,
}

/// Words a value follows, so a minus after one is a sign.
const SIGNED: &[&str] = &[
    "between",
    "and",
    "than",
    "at",
    "by",
    "from",
    "to",
    "after",
    "before",
    "above",
    "below",
    "or",
    "reference",
    "center",
    "scale",
    "offset",
    "value",
];

/// A value cut into tokens.
fn tokens(text: &str) -> Vec<Token<'_>> {
    let mut out: Vec<Token> = Vec::new();
    let mut i = 0;
    let mut spaced = false;
    while let Some(c) = text[i..].chars().next() {
        if c.is_whitespace() {
            spaced = true;
            i += c.len_utf8();
            continue;
        }
        // `between -1 and 1`: a minus after a domain's word is a sign.
        let after_operand = out.last().is_some_and(|t| {
            matches!(t.kind, Kind::Operand | Kind::Close | Kind::Unit) && !SIGNED.contains(&t.text)
        });
        let word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
        // `unit = [mg/L]` inside a record is a unit too; a list of one word is laid out alike.
        let unit = (c == '[').then(|| unit_end(text, i)).flatten();
        let (end, kind) = if let Some(end) = unit {
            (end, Kind::Unit)
        } else if c == '"' {
            (string_end(text, i), Kind::Operand)
        } else if ["->", ">="].iter().any(|two| text[i..].starts_with(two)) {
            (i + 2, Kind::Operator)
        } else if c.is_ascii_digit() || c == '.' {
            (number_end(text, i), Kind::Operand)
        } else if word(c) {
            let rest = text[i..].find(|c: char| !word(c)).unwrap_or(text.len() - i);
            (i + rest, Kind::Operand)
        } else {
            let kind = match c {
                '(' | '[' | '{' => Kind::Open,
                ')' | ']' | '}' => Kind::Close,
                ',' => Kind::Comma,
                '-' | '+' if !after_operand => Kind::Sign,
                '+' | '-' | '*' | '/' | '^' | '=' | '>' => Kind::Operator,
                _ => Kind::Other,
            };
            (i + c.len_utf8(), kind)
        };
        out.push(Token {
            text: &text[i..end],
            kind,
            spaced,
        });
        spaced = false;
        i = end;
    }
    out
}

/// Where a string opened at `at` ends, past its closing quote. One with no closing quote runs to
/// the end of `text`, unlike [`crate::syntax::string_end`]'s, which stops at the line: what
/// follows a lost quote is left as it was written, since joining lines there would move text into
/// the string.
fn string_end(text: &str, at: usize) -> usize {
    let mut escaped = false;
    for (i, c) in text[at + 1..].char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return at + i + 2,
            _ => {}
        }
    }
    text.len()
}

/// The end of a number, an exponent's sign included; letters after it stay with it.
fn number_end(text: &str, at: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = at;
    while i < bytes.len() {
        let sign = matches!(bytes[i], b'+' | b'-')
            && matches!(bytes[i - 1], b'e' | b'E')
            && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
            && i > at + 1;
        if !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_' || sign) {
            break;
        }
        i += 1;
    }
    i.max(at + 1)
}

/// Whether space goes between two tokens. A phrase's own hyphen (`non-linear`) stays tight.
fn gap(before: &Token, after: &Token) -> bool {
    match (before.kind, after.kind) {
        (Kind::Open, _) | (_, Kind::Close | Kind::Comma) => false,
        (Kind::Comma, _) => true,
        // `- 3` is a negation and `-3` a number.
        (Kind::Sign, _) => after.spaced,
        (Kind::Other, _) | (_, Kind::Other) => after.spaced,
        (Kind::Operand, Kind::Open) => before.text == "blocks" || after.text == "[",
        // A port of a child whose name is in quotes: `"my-pk".CP`. The rows of a report:
        // `diagnostics(run).residuals`.
        (Kind::Operand | Kind::Close, Kind::Operand)
            if after.text.starts_with('.') || before.text.ends_with('.') =>
        {
            after.spaced
        }
        _ => true,
    }
}

/// Tokens on one line, spaced by [`gap`].
fn joined(tokens: &[Token]) -> String {
    let mut out = String::new();
    for (i, token) in tokens.iter().enumerate() {
        if i > 0 && gap(&tokens[i - 1], token) {
            out.push(' ');
        }
        out.push_str(token.text);
    }
    out
}

/// Letters, spaces and hyphens alone: a phrase, whose hyphens are no operators.
fn is_phrase(text: &str) -> bool {
    text.contains('-')
        && text
            .split(|c: char| c.is_whitespace() || c == '-')
            .all(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_lowercase()))
}

/// The words of a text with one space between them.
fn collapsed(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A value on one line, a phrase keeping its hyphens.
fn tidy(text: &str) -> String {
    if is_phrase(text) {
        collapsed(text)
    } else {
        joined(&tokens(text))
    }
}

/// The columns a text takes.
fn width(text: &str) -> usize {
    text.chars().count()
}

/// The value over as many lines as it needs, `used` columns being taken on the first. A line
/// breaks after a comma or, with `operators`, an operator, at the shallowest place it can.
fn wrapped(tokens: &[Token], indent: &str, used: usize, operators: bool) -> String {
    let continued = format!("{indent}{INDENT}");
    let mut lines: Vec<String> = Vec::new();
    let mut start = 0;
    while start < tokens.len() {
        let room = WIDTH
            - if lines.is_empty() {
                used.min(WIDTH)
            } else {
                continued.len()
            };
        if width(&joined(&tokens[start..])) <= room {
            lines.push(joined(&tokens[start..]));
            break;
        }
        let mut depth = 0usize;
        let mut best: Option<(usize, usize)> = None;
        for i in start..tokens.len() - 1 {
            match tokens[i].kind {
                Kind::Open => depth += 1,
                Kind::Close => depth = depth.saturating_sub(1),
                _ => {}
            }
            let fits = width(&joined(&tokens[start..=i])) <= room;
            if !fits && best.is_some() {
                break;
            }
            let breaks = tokens[i].kind == Kind::Comma
                || operators
                    && tokens[i].kind == Kind::Operator
                    && !matches!(tokens[i].text, "=" | "^");
            if breaks && best.is_none_or(|(d, _)| depth <= d) {
                best = Some((depth, i));
            }
        }
        let end = best.map_or(tokens.len() - 1, |(_, i)| i);
        lines.push(joined(&tokens[start..=end]));
        start = end + 1;
    }
    lines.join(&format!("\n{continued}"))
}

/// Whether the laid-out row reads back as one finished row with the same words.
fn reads_back(laid: &str, tokens_of: &str) -> bool {
    let document = read(&format!("Outputs\n{laid}\n"));
    let same = |a: &str, b: &str| {
        tokens(a)
            .iter()
            .map(|t| t.text)
            .eq(tokens(b).iter().map(|t| t.text))
    };
    match document.items.as_slice() {
        [Item::Heading(_), Item::Row(row)] => {
            row.problem.is_none() && same(row.range.text(&document.clean), tokens_of)
        }
        _ => false,
    }
}

/// A row's key, `=` and value laid out, the key padded to `pad`.
fn laid_out(indent: &str, key: &str, value: &str, pad: usize) -> String {
    let head = format!("{indent}{key:pad$} = ");
    // A unit row holds a UCUM code: `mg/L` is one word and no division.
    if normal(key) == "unit" && pad == 0 {
        return head + &collapsed(value);
    }
    let whole = tidy(value);
    if width(&head) + width(&whole) <= WIDTH || is_phrase(value) {
        return head + &whole;
    }
    let tokens = tokens(value);
    let all = format!("{key} = {value}");
    [true, false]
        .into_iter()
        .map(|operators| head.clone() + &wrapped(&tokens, indent, width(&head), operators))
        .find(|laid| reads_back(laid, &all))
        .unwrap_or(head + &whole)
}

/// A row's key as it is laid out.
fn key_of(document: &Document, row: &Row) -> String {
    let key = row.key.text(&document.clean);
    match crate::assemble::derivative_of(key) {
        Some(state) => format!("d({state})/dt"),
        None => tidy_key(key),
    }
}

/// A key keeps its words and hyphens; commas are followed by one space.
fn tidy_key(key: &str) -> String {
    if key.contains('"') {
        return tidy(key);
    }
    let parts: Vec<String> = key.split(',').map(collapsed).collect();
    parts.join(", ")
}

/// Rows that are aligned with each other: consecutive, with an `=`, of one table or all
/// derivatives.
fn aligned(document: &Document, section: Option<Heading>, row: &Row) -> bool {
    let derivative = crate::assemble::derivative_of(row.key.text(&document.clean)).is_some();
    let table = match section {
        // The other rows say how a block is read, or when an occasion begins.
        Some(Heading::SubjectVariability | Heading::Variability) => {
            let key = normal(row.key.text(&document.clean));
            let first = key.split([' ', ',']).next().unwrap_or_default();
            [
                "variance",
                "sd",
                "covariance",
                "correlation",
                "factor",
                "other",
            ]
            .contains(&first)
        }
        Some(Heading::Plot(PlotHeading::Table)) => {
            normal(row.key.text(&document.clean)).starts_with("column ")
        }
        other => other.is_some_and(Heading::is_table),
    };
    row.value.is_some() && !is_kept(document, row) && (derivative || table)
}

/// Rows under a sub-heading are a table of their own.
fn grouped(document: &Document, group: bool, row: &Row) -> bool {
    group && row.value.is_some() && !is_kept(document, row)
}

/// Whether a row is left as written: unfinished, with a comment inside, or no row at all, which
/// laid out might read as a heading.
fn is_kept(document: &Document, row: &Row) -> bool {
    row.inner_comment
        || row.problem.is_some()
        || row.key.start == row.key.end
        || row.value.is_none() && !is_keyword_row(row.range.text(&document.clean))
}

/// Whether a row is a sub-heading.
fn is_group(document: &Document, row: &Row) -> bool {
    row.value.is_none() && is_group_row(row.range.text(&document.clean))
}

/// A heading as it is laid out; one with a problem keeps its words.
fn heading_text(document: &Document, line: &HeadingLine) -> String {
    let clean = &document.clean;
    if line.problem.is_some() {
        return collapsed(line.range.text(clean));
    }
    let mut out = line.heading.words().to_string();
    if let Some(id) = line.id {
        out.push(' ');
        out.push_str(id.text(clean));
    }
    if let Some(from) = line.from {
        out.push_str(" from ");
        out.push_str(from.text(clean));
    }
    out
}

/// The items with their blank lines settled: one above a heading and its comments, none after a
/// heading, never two together, none at either end.
fn spaced<'i>(document: &'i Document, calls: &Calls) -> Vec<&'i Item> {
    let begins = |item: &Item| match called(calls, item) {
        Some((Part::Heading, nested)) => Some(nested),
        _ => None,
    };
    let mut out: Vec<&Item> = Vec::new();
    for item in &document.items {
        let sets_in = begins(item) == Some(true);
        match item {
            Item::Blank => {
                let call = out.last().is_some_and(|last| begins(last).is_some());
                if !call && !matches!(out.last(), None | Some(Item::Blank | Item::Heading(_))) {
                    out.push(item);
                }
            }
            Item::Row(row) if begins(item).is_none() && !is_group(document, row) => out.push(item),
            _ if (sets_in || matches!(item, Item::Row(_)) && begins(item).is_none())
                && matches!(out.last(), Some(Item::Heading(_)))
                && begins(out[out.len() - 1]).is_none() =>
            {
                out.push(item)
            }
            Item::Heading(_) | Item::Row(_) => {
                let above = out
                    .iter()
                    .rposition(|i| !matches!(i, Item::Comment(_)))
                    .map_or(0, |i| i + 1);
                if above > 0 && !matches!(out[above - 1], Item::Blank) {
                    out.insert(above, &Item::Blank);
                }
                out.push(item);
            }
            Item::Comment(_) => out.push(item),
        }
    }
    while matches!(out.last(), Some(Item::Blank)) {
        out.pop();
    }
    out
}

/// Whether the comment at `at` stands with the rows of a section rather than above a heading.
fn among_rows(calls: &Calls, items: &[&Item], at: usize) -> bool {
    let next = items[at..].iter().find(|i| !matches!(i, Item::Comment(_)));
    let before = items[..at]
        .iter()
        .rev()
        .find(|i| !matches!(i, Item::Comment(_)));
    if let Some((Part::Heading, nested)) = next.and_then(|next| called(calls, next)) {
        return nested;
    }
    match next {
        Some(Item::Row(_)) => true,
        Some(Item::Heading(_)) => false,
        _ => matches!(before, Some(Item::Row(_) | Item::Heading(_))),
    }
}

/// The widths of a run of parameter rows: value and unit.
fn columns(rows: &[(&Row, String)]) -> Option<(usize, usize)> {
    let mut widths = (0, 0);
    for (_, value) in rows {
        let (number, unit, _) = parameter(value)?;
        widths = (widths.0.max(width(number)), widths.1.max(width(unit)));
    }
    Some(widths)
}

/// `5 [L/h] positive` in its three parts.
fn parameter(value: &str) -> Option<(&str, &str, &str)> {
    let open = value.find('[')?;
    let end = unit_end(value, open)?;
    let number = value[..open].trim();
    (!number.is_empty() && !number.contains(char::is_whitespace))
        .then(|| (number, &value[open..end], value[end..].trim()))
}

/// Lays a document out again. What an extension adds is left as written; [`format_in`] knows it.
pub fn format(source: &str) -> Formatted {
    laid(source, &|_| BTreeMap::new())
}

/// Lays a document out again, the calls of the extensions `host` gives too.
pub fn format_in(source: &str, host: &dyn Host) -> Formatted {
    laid(source, &|document| {
        let (extensions, _) = extension::in_force(document, host);
        extension::parts(document, &extensions)
    })
}

/// The lines of calls, by where each begins, with whether its call stands in a section.
type Calls = BTreeMap<usize, (Part, bool)>;

/// Where a line of a call begins, and what it is.
fn called(calls: &Calls, item: &Item) -> Option<(Part, bool)> {
    let start = match item {
        Item::Heading(line) => line.range.start,
        Item::Row(row) if row.problem.is_none() && !row.inner_comment => row.range.start,
        _ => return None,
    };
    calls.get(&start).copied()
}

/// The lines of a call from `items[0]` on that are laid out together, each with its comment.
fn call_lines(document: &Document, calls: &Calls, items: &[&Item]) -> Vec<(String, Option<Range>)> {
    let clean = &document.clean;
    let (first, nested) = called(calls, items[0]).expect("a line of a call");
    let alike = |part: Part| match (first, part) {
        (Part::Row(_), Part::Row(_)) => true,
        (first, part) => first == part,
    };
    let rows = items
        .iter()
        .map_while(|item| match (item, called(calls, item)) {
            (Item::Row(row), Some((part, _))) if alike(part) => Some(row),
            _ => None,
        });
    let rows: Vec<&Row> = rows.collect();
    let indent = if nested { GROUPED } else { INDENT };
    let cells: Vec<Vec<String>> = match first {
        Part::Heading => {
            let (range, comment) = match items[0] {
                Item::Heading(line) => (line.range, line.comment),
                Item::Row(row) => (row.range, row.comment),
                _ => unreachable!("a call begins with a line"),
            };
            let text = collapsed(range.text(clean).trim_end_matches(':'));
            let indent = if nested { INDENT } else { "" };
            return vec![(format!("{indent}{text}"), comment)];
        }
        Part::Row(_) => {
            let pad = rows
                .iter()
                .map(|r| width(&collapsed(r.key.text(clean))))
                .max();
            let lines = rows.iter().map(|row| {
                let value = row.value.expect("a value").text(clean);
                let key = collapsed(row.key.text(clean));
                let pad = pad.unwrap_or(0);
                let unit = matches!(calls.get(&row.range.start), Some((Part::Row(true), _)));
                let line = if unit {
                    format!("{indent}{key:pad$} = {}", collapsed(value))
                } else {
                    laid_out(indent, &key, value, pad)
                };
                (line, row.comment)
            });
            return lines.collect();
        }
        Part::Cells(_) => rows
            .iter()
            .map(|row| {
                let cells = commas(clean, row.range).into_iter();
                cells.map(|cell| tidy(cell.text(clean))).collect()
            })
            .collect(),
    };
    let widest = |i: usize| {
        cells
            .iter()
            .filter_map(|c| c.get(i))
            .map(|c| width(c))
            .max()
    };
    let lines = rows.iter().zip(&cells).map(|(row, cells)| {
        let mut line = indent.to_string();
        for (i, cell) in cells.iter().enumerate() {
            line.push_str(cell);
            if i + 1 < cells.len() {
                line.push(',');
                let gap = widest(i).unwrap_or(0) - width(cell) + 1;
                line.push_str(&" ".repeat(gap));
            }
        }
        (line, row.comment)
    });
    lines.collect()
}

fn laid(source: &str, calls: &dyn Fn(&Document) -> Calls) -> Formatted {
    let document = read(source);
    let calls = calls(&document);
    let clean = &document.clean;
    let items = spaced(&document, &calls);
    let mut kept = Vec::new();
    let mut out = String::new();
    let mut section = None;
    // Rows under a sub-heading are set in once more.
    let mut group = false;
    let mut i = 0;
    while i < items.len() {
        let end = |out: &mut String, comment: Option<Range>| {
            if let Some(comment) = comment {
                out.push_str("  ");
                out.push_str(comment.text(source));
            }
            out.push('\n');
        };
        let indent = match section {
            // What is said before the first heading, such as the default build.
            None => "",
            Some(_) if group => GROUPED,
            Some(_) => INDENT,
        };
        if let Some((part, nested)) = called(&calls, items[i]) {
            if part == Part::Heading {
                group = false;
                if !nested {
                    section = None;
                }
            }
            let lines = call_lines(&document, &calls, &items[i..]);
            i += lines.len();
            for (line, comment) in lines {
                out.push_str(&line);
                end(&mut out, comment);
            }
            continue;
        }
        match items[i] {
            Item::Blank => out.push('\n'),
            Item::Comment(range) => {
                if among_rows(&calls, &items, i) {
                    let next = items[i..].iter().find(|i| !matches!(i, Item::Comment(_)));
                    let call = next.and_then(|next| called(&calls, next));
                    let opens = matches!(call, Some((Part::Heading, _)))
                        || matches!(next, Some(Item::Row(row)) if is_group(&document, row));
                    out.push_str(if opens { INDENT } else { indent });
                }
                out.push_str(range.text(source));
                out.push('\n');
            }
            Item::Heading(line) => {
                section = Some(line.heading);
                group = false;
                out.push_str(&heading_text(&document, line));
                end(&mut out, line.comment);
            }
            Item::Row(row) if is_kept(&document, row) => {
                // The lines as they are, the first one's own indentation included.
                let start = source[..row.range.start].rfind('\n').map_or(0, |i| i + 1);
                let stop = row.comment.map_or(row.range.end, |c| c.end);
                out.push_str(&source[start..stop]);
                out.push('\n');
                kept.push(row.range);
            }
            Item::Row(row) if is_group(&document, row) => {
                group = true;
                out.push_str(INDENT);
                out.push_str(&tidy_key(&group_text(row.range.text(clean))));
                end(&mut out, row.comment);
            }
            Item::Row(row)
                if aligned(&document, section, row) || grouped(&document, group, row) =>
            {
                let run: Vec<(&Row, String)> = items[i..]
                    .iter()
                    .map_while(|item| match item {
                        Item::Row(row)
                            if aligned(&document, section, row)
                                || grouped(&document, group, row) =>
                        {
                            // Tidied first, so the columns are those of the text written.
                            Some((row, tidy(row.value.expect("a value").text(clean))))
                        }
                        _ => None,
                    })
                    .collect();
                let keys: Vec<String> = run.iter().map(|(row, _)| key_of(&document, row)).collect();
                let pad = keys.iter().map(|k| width(k)).max().unwrap_or(0);
                let widths = matches!(section, Some(Heading::Parameters(_)))
                    .then(|| columns(&run))
                    .flatten();
                for ((row, value), key) in run.iter().zip(&keys) {
                    match (widths, parameter(value)) {
                        (Some((n, u)), Some((number, unit, domain))) => {
                            let line = format!(
                                "{INDENT}{key:pad$} = {number:n$} {unit:u$} {}",
                                collapsed(domain)
                            );
                            out.push_str(line.trim_end());
                        }
                        _ => out.push_str(&laid_out(indent, key, value, pad)),
                    }
                    end(&mut out, row.comment);
                }
                i += run.len();
                continue;
            }
            Item::Row(row) => {
                match row.value {
                    Some(value) => {
                        let key = key_of(&document, row);
                        out.push_str(&laid_out(indent, &key, value.text(clean), 0));
                    }
                    None => {
                        out.push_str(INDENT);
                        out.push_str(&tidy(row.range.text(clean)));
                    }
                }
                end(&mut out, row.comment);
            }
        }
        i += 1;
    }
    Formatted { text: out, kept }
}
