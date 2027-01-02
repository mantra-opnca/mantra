//! The lines of a document: headings, rows, comments and blanks, each with its byte range.
//!
//! A line belongs to the heading above it; indentation says nothing. A row runs over several
//! lines while a bracket is open or the line ends with an operator or a comma, and an unfinished
//! row ends where the next heading or row begins, so a missing parenthesis costs its own row and
//! nothing after it. Reading never fails: what is wrong is kept in the tree and reported there.

use crate::diagnostic::Range;
use crate::vocabulary::{distance, normal, Heading, PlotHeading};

/// A document as read: its text, the same text with every comment blanked to spaces (so offsets
/// agree), and its items in order.
#[derive(Debug, Clone)]
pub struct Document {
    pub source: String,
    pub clean: String,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Blank,
    /// A comment on a line of its own.
    Comment(Range),
    Heading(HeadingLine),
    Row(Row),
}

/// Why a line is not what it begins as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub code: &'static str,
    pub range: Range,
    pub message: String,
    pub replacement: Option<(Range, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadingLine {
    pub heading: Heading,
    pub range: Range,
    /// The id it gives, quotes included.
    pub id: Option<Range>,
    /// The component an `Observe` reads.
    pub from: Option<Range>,
    pub comment: Option<Range>,
    pub problem: Option<Problem>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The row without its trailing comment, over every line it runs.
    pub range: Range,
    /// What is before the first `=` outside brackets, or the whole row where it has none.
    pub key: Range,
    /// What is after it.
    pub value: Option<Range>,
    /// The comment at the end of its last line.
    pub comment: Option<Range>,
    /// Whether a comment sits between its lines.
    pub inner_comment: bool,
    pub problem: Option<Problem>,
}

/// The range of `range` without the space around it.
pub fn trim(text: &str, range: Range) -> Range {
    let piece = &text[range.start..range.end];
    let start = range.start + (piece.len() - piece.trim_start().len());
    Range::new(start, (range.start + piece.trim_end().len()).max(start))
}

/// Where a string opened at `at` ends, past its closing quote; the end of the line if it has none.
pub(crate) fn string_end(text: &str, at: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = at + 1;
    while i < bytes.len() && bytes[i] != b'\n' {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return i + 1,
            _ => i += 1,
        }
    }
    i.min(text.len())
}

/// The end of a unit written at `at` (`[mg/L]`, `[10*9/L]`, `[[arb'U]/mL]`), or none where the
/// bracket opens a list.
pub fn unit_end(text: &str, at: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut annotation = false;
    for (i, c) in text[at..].char_indices() {
        match c {
            '\n' => return None,
            '{' if !annotation => annotation = true,
            '}' if annotation => annotation = false,
            _ if annotation => {}
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return (i > 1).then_some(at + i + 1);
                }
            }
            ',' | '=' | '"' | '+' => return None,
            c if c.is_whitespace() => return None,
            _ => {}
        }
    }
    None
}

/// Where a line's comment begins.
fn comment_start(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => return Some(i),
            b'"' => i = string_end(line, i),
            b'[' => i = unit_end(line, i).unwrap_or(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// What a scan of a row's text so far found.
#[derive(Default)]
struct Scan {
    /// The brackets still open, with where each was opened.
    open: Vec<usize>,
    /// The first `=` outside brackets.
    equals: Option<usize>,
}

impl Scan {
    /// Scans `range`, passing over strings and units whole.
    fn read(&mut self, text: &str, range: Range) {
        let bytes = text.as_bytes();
        let mut i = range.start;
        while i < range.end {
            match bytes[i] {
                b'"' => {
                    i = string_end(text, i);
                    continue;
                }
                b'[' => {
                    if let Some(end) = unit_end(text, i) {
                        i = end;
                        continue;
                    }
                    self.open.push(i);
                }
                b'(' | b'{' => self.open.push(i),
                b')' | b']' | b'}' => {
                    self.open.pop();
                }
                b'=' if self.open.is_empty() && self.equals.is_none() => self.equals = Some(i),
                _ => {}
            }
            i += 1;
        }
    }
}

/// Whether a line ending so goes on in the next.
fn is_continued(last: char) -> bool {
    matches!(last, '+' | '-' | '*' | '/' | '^' | ',' | '=')
}

/// Whether `text` begins a row of its own, whatever came before it.
fn begins_row(text: &str) -> bool {
    if is_keyword_row(text) {
        return true;
    }
    let mut scan = Scan::default();
    scan.read(text, Range::new(0, text.len()));
    scan.equals.is_some_and(|at| {
        let key = text[..at].trim();
        key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == '"')
            && !key.contains(['+', '*', '^', '['])
    })
}

/// A row with no `=`: `State A, B`, `Dose into A`, `Connect A.X -> B.Y`, and a sub-heading.
pub fn is_keyword_row(text: &str) -> bool {
    is_state_row(text)
        || is_dose_row(text)
        || is_connect_row(text)
        || is_use_row(text)
        || is_group_row(text)
}

/// The sub-headings of a section, each with whether names follow it.
const GROUPS: &[(&str, bool)] = &[
    ("initial logits", false),
    ("transition logits from", true),
    ("transition rates from", true),
    ("correlation", true),
    ("emissions", false),
    ("regimen", false),
    ("call", true),
];

/// A sub-heading: the rows under it, up to the next one or the next heading, are read together.
pub fn is_group_row(text: &str) -> bool {
    group_words(text).is_some()
}

/// How many words of `text` say which sub-heading it is, with what they are.
fn group_words(text: &str) -> Option<(&'static str, usize)> {
    let mut scan = Scan::default();
    scan.read(text, Range::new(0, text.len()));
    if scan.equals.is_some() {
        return None;
    }
    let text = text.strip_suffix(':').unwrap_or(text);
    GROUPS.iter().find_map(|(words, named)| {
        let count = words.split(' ').count();
        let typed: Vec<&str> = text.split_whitespace().collect();
        let same = typed.len() >= count && typed[..count].join(" ").eq_ignore_ascii_case(words);
        (same && (typed.len() > count) == *named).then_some((*words, count))
    })
}

/// The sub-heading a line without `=` was perhaps meant to be.
pub(crate) fn near_group(text: &str) -> Option<String> {
    let typed: Vec<&str> = text.split_whitespace().collect();
    GROUPS
        .iter()
        .filter_map(|(words, named)| {
            let count = words.split(' ').count();
            let fits = typed.len() >= count && (typed.len() > count) == *named;
            let edits = fits.then(|| distance(&typed[..count].join(" ").to_lowercase(), words))?;
            let names = typed[count..].join(" ");
            (edits <= 2).then(|| (edits, group_text(&format!("{words} {names}"))))
        })
        .min()
        .map(|(_, text)| text)
}

/// A sub-heading as the formatter writes it: its own words in their case, the names kept.
pub fn group_text(text: &str) -> String {
    let text = text.trim_end_matches(':').trim_end();
    let Some((words, count)) = group_words(text) else {
        return text.into();
    };
    let names: Vec<&str> = text.split_whitespace().skip(count).collect();
    let words = format!(
        "{}{} {}",
        words[..1].to_uppercase(),
        &words[1..],
        names.join(" ")
    );
    words.trim_end().into()
}

/// Whether `text` begins with `words`, in any case, and goes on after them.
fn begins_with(text: &str, words: &[&str]) -> bool {
    let mut found = text.split_whitespace();
    words
        .iter()
        .all(|w| found.next().is_some_and(|f| f.eq_ignore_ascii_case(w)))
        && found.next().is_some()
}

pub fn is_state_row(text: &str) -> bool {
    begins_with(text, &["state"])
}

pub fn is_dose_row(text: &str) -> bool {
    begins_with(text, &["dose", "into"])
}

pub fn is_connect_row(text: &str) -> bool {
    begins_with(text, &["connect"])
}

/// `Use DSL extension lab.transit`, which names syntax the document is written with.
pub fn is_use_row(text: &str) -> bool {
    begins_with(text, &["use", "dsl", "extension"])
}

/// `range` cut at its commas outside brackets and strings.
pub(crate) fn commas(text: &str, range: Range) -> Vec<Range> {
    let mut out = Vec::new();
    let mut start = range.start;
    for (at, _) in crate::forms::top_level(text, range) {
        if text[at..].starts_with(',') {
            out.push(trim(text, Range::new(start, at)));
            start = at + 1;
        }
    }
    out.push(trim(text, Range::new(start, range.end)));
    out
}

impl Document {
    /// Its items as part of a longer text, `by` bytes further on.
    pub(crate) fn shifted(self, by: usize) -> impl Iterator<Item = Item> {
        let at = move |r: Range| Range::new(r.start + by, r.end + by);
        let problem = move |p: Option<Problem>| {
            p.map(|p| Problem {
                range: at(p.range),
                replacement: p.replacement.map(|(r, text)| (at(r), text)),
                ..p
            })
        };
        self.items.into_iter().map(move |item| match item {
            Item::Blank => Item::Blank,
            Item::Comment(range) => Item::Comment(at(range)),
            Item::Heading(line) => Item::Heading(HeadingLine {
                heading: line.heading,
                range: at(line.range),
                id: line.id.map(at),
                from: line.from.map(at),
                comment: line.comment.map(at),
                problem: problem(line.problem),
            }),
            Item::Row(row) => Item::Row(Row {
                range: at(row.range),
                key: at(row.key),
                value: row.value.map(at),
                comment: row.comment.map(at),
                inner_comment: row.inner_comment,
                problem: problem(row.problem),
            }),
        })
    }
}

/// The pieces of `range` between spaces, a quoted string being one piece.
pub fn pieces(text: &str, range: Range) -> Vec<Range> {
    let mut out = Vec::new();
    let mut i = range.start;
    while i < range.end {
        let c = text[i..].chars().next().expect("a character starts here");
        if c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        let start = i;
        while i < range.end {
            let c = text[i..].chars().next().expect("a character starts here");
            if c.is_whitespace() {
                break;
            }
            i = if c == '"' {
                string_end(text, i).min(range.end)
            } else {
                i + c.len_utf8()
            };
        }
        out.push(Range::new(start, i));
    }
    out
}

/// Whether a document whose first line is `line` is a figure's: that line is a `Plot` heading.
fn begins_a_plot(line: &str) -> bool {
    let mut scan = Scan::default();
    scan.read(line, Range::new(0, line.len()));
    let first = line.trim_end_matches(':').split_whitespace().next();
    scan.equals.is_none()
        && first.is_some_and(|w| w.eq_ignore_ascii_case(PlotHeading::Plot.words()))
}

/// Whether `source` is the document of a figure, and of no model: it begins with `Plot`.
pub fn is_plot(source: &str) -> bool {
    source
        .lines()
        .map(|line| line[..comment_start(line).unwrap_or(line.len())].trim())
        .find(|line| !line.is_empty())
        .is_some_and(begins_a_plot)
}

/// Reads a line as one of the headings `known`; `None` where it is not one.
fn heading(clean: &str, line: Range, known: &[Heading]) -> Option<HeadingLine> {
    let mut range = line;
    if range.text(clean).ends_with(':') {
        range = trim(clean, Range::new(range.start, range.end - 1));
    }
    let text = range.text(clean);
    let mut scan = Scan::default();
    scan.read(clean, range);
    if scan.equals.is_some() || text.ends_with(is_continued) || is_keyword_row(text) {
        return None;
    }
    let words = pieces(clean, range);
    let prefix = |k: usize| normal(&clean[range.start..words[k - 1].end]);
    let exact = known.iter().find_map(|h| {
        // Case and space alone are free; `Gauss-Hermite` may be written as two words.
        let same = |k: &usize| {
            let typed = &clean[range.start..words[*k - 1].end];
            let typed = typed.split_whitespace().collect::<Vec<_>>().join(" ");
            typed.eq_ignore_ascii_case(h.words())
                || typed.eq_ignore_ascii_case(&h.words().replace('-', " "))
        };
        (1..=words.len().min(5)).find(same).map(|k| (*h, k))
    });
    if let Some((found, k)) = exact {
        return Some(complete(clean, range, found, &words[k..], None));
    }
    // A misspelled heading opens the section it was meant to, so its rows are still read.
    let near = known
        .iter()
        .flat_map(|h| (1..=words.len().min(5)).map(move |k| (*h, k)))
        .filter(|(h, k)| {
            let rest = words.len() - k;
            let named = if h.takes_id() { rest >= 1 } else { rest == 0 };
            h.words().len() > 4 && (named || h.id_is_optional())
        })
        .map(|(h, k)| (distance(&prefix(k), &normal(h.words())), h, k))
        .filter(|(d, h, _)| *d <= 1 + h.words().len() / 10)
        .min_by_key(|(d, _, _)| *d);
    let (_, found, k) = near?;
    let typed = Range::new(range.start, words[k - 1].end);
    let problem = Problem {
        code: "unknown_heading",
        range: typed,
        message: format!(
            "`{}` is not a heading; read as `{}`",
            typed.text(clean),
            found.words()
        ),
        replacement: Some((typed, found.words().to_string())),
    };
    Some(complete(clean, range, found, &words[k..], Some(problem)))
}

/// A heading with what follows its words.
fn complete(
    clean: &str,
    range: Range,
    heading: Heading,
    rest: &[Range],
    problem: Option<Problem>,
) -> HeadingLine {
    let mut line = HeadingLine {
        heading,
        range,
        id: None,
        from: None,
        comment: None,
        problem,
    };
    let mut complain = |code, range, message: String| {
        line.problem.get_or_insert(Problem {
            code,
            range,
            message,
            replacement: None,
        });
    };
    let words = heading.words();
    match (heading, rest) {
        (Heading::Observe | Heading::Plot(PlotHeading::Layer), [id, from, component])
            if from.text(clean).eq_ignore_ascii_case("from") =>
        {
            line.id = Some(*id);
            line.from = Some(*component);
        }
        (Heading::Observe, _) => {
            complain(
                "incomplete_heading",
                range,
                "write `Observe NAME from COMPONENT`: the measurement and the component it reads"
                    .into(),
            );
            line.id = rest.first().copied();
        }
        (Heading::Plot(PlotHeading::Layer), rest) if rest.len() != 1 => {
            complain(
                "incomplete_heading",
                range,
                "write `Layer NAME from TABLE`: the layer and the table it draws, each in quotes \
                 where it has a space"
                    .into(),
            );
            line.id = rest.first().copied();
        }
        (h, [id]) if h.takes_id() => line.id = Some(*id),
        (h, []) if h.takes_id() && !h.id_is_optional() => {
            complain(
                "incomplete_heading",
                range,
                format!("`{words}` needs a name after it"),
            );
        }
        (h, [id, .., last]) if h.takes_id() => {
            let all = Range::new(id.start, last.end);
            complain(
                "heading_name",
                all,
                format!(
                    "a name with a space is written in quotes: `{words} \"{}\"`",
                    all.text(clean)
                ),
            );
            line.id = Some(*id);
        }
        (_, []) => {}
        (_, [first, ..]) => complain(
            "heading_name",
            Range::new(first.start, range.end),
            format!("`{words}` takes no name"),
        ),
    }
    line
}

/// Reads a document. Every byte of `source` is in one of its items or is space between them.
pub fn read(source: &str) -> Document {
    let mut clean = String::with_capacity(source.len());
    let mut lines = Vec::new();
    let mut at = 0;
    for physical in source.split_inclusive('\n') {
        let comment = comment_start(physical).map(|i| {
            let end = physical.trim_end_matches(['\n', '\r']).trim_end().len();
            Range::new(at + i, at + end.max(i))
        });
        match comment {
            Some(range) => {
                clean.push_str(&source[at..range.start]);
                clean.extend(std::iter::repeat_n(' ', range.end - range.start));
                clean.push_str(&source[range.end..at + physical.len()]);
            }
            None => clean.push_str(physical),
        }
        lines.push((Range::new(at, at + physical.len()), comment));
        at += physical.len();
    }
    let content: Vec<Range> = lines
        .iter()
        .map(|(range, _)| trim(&clean, *range))
        .collect();
    let known = match is_plot(source) {
        true => Heading::of_a_plot(),
        false => Heading::all(),
    };
    let headings: Vec<Option<HeadingLine>> = content
        .iter()
        .map(|range| {
            (range.start < range.end)
                .then(|| heading(&clean, *range, &known))
                .flatten()
        })
        .collect();

    let mut items = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let comment = lines[i].1;
        if content[i].start == content[i].end {
            items.push(comment.map_or(Item::Blank, Item::Comment));
            i += 1;
        } else if let Some(line) = &headings[i] {
            items.push(Item::Heading(HeadingLine {
                comment,
                ..line.clone()
            }));
            i += 1;
        } else {
            let (row, last) = row(&clean, &content, &lines, &headings, i);
            items.push(Item::Row(row));
            i = last + 1;
        }
    }
    Document {
        source: source.to_string(),
        clean,
        items,
    }
}

/// The row beginning at line `first`, and its last line.
fn row(
    clean: &str,
    content: &[Range],
    lines: &[(Range, Option<Range>)],
    headings: &[Option<HeadingLine>],
    first: usize,
) -> (Row, usize) {
    let mut scan = Scan::default();
    scan.read(clean, content[first]);
    let mut last = first;
    let mut inner_comment = false;
    let mut unfinished = false;
    loop {
        let ending = content[last].text(clean).chars().next_back().unwrap_or(' ');
        if scan.open.is_empty() && !is_continued(ending) {
            break;
        }
        let next = (last + 1..content.len()).find(|j| content[*j].start < content[*j].end);
        let continues = next.filter(|j| {
            let inside = !scan.open.is_empty() && matches!(ending, ',' | '(' | '[' | '{');
            headings[*j].is_none() && (inside || !begins_row(content[*j].text(clean)))
        });
        let Some(next) = continues else {
            unfinished = true;
            break;
        };
        inner_comment |= lines[last..next]
            .iter()
            .any(|(_, comment)| comment.is_some());
        scan.read(clean, content[next]);
        last = next;
    }
    let range = Range::new(content[first].start, content[last].end);
    let problem = unfinished.then(|| match scan.open.last() {
        Some(open) => Problem {
            code: "unclosed_bracket",
            range: Range::new(*open, *open + 1),
            message: format!("this `{}` is never closed", &clean[*open..*open + 1]),
            replacement: None,
        },
        None => Problem {
            code: "unfinished_row",
            range: Range::new(range.end - 1, range.end),
            message: format!(
                "something is missing after `{}`",
                &clean[range.end - 1..range.end]
            ),
            replacement: None,
        },
    });
    let (key, value) = match scan.equals {
        Some(at) => (
            trim(clean, Range::new(range.start, at)),
            Some(trim(clean, Range::new(at + 1, range.end))),
        ),
        None => (range, None),
    };
    (
        Row {
            range,
            key,
            value,
            comment: lines[last].1,
            inner_comment,
            problem,
        },
        last,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(document: &Document) -> Vec<&str> {
        document
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Row(row) => Some(row.range.text(&document.clean)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn an_unclosed_bracket_ends_at_the_next_row_or_heading() {
        let text = "Individual parameters\n A = B * exp(C\n D = E\n F = (G +\nOutputs\n H = I\n";
        let document = read(text);
        assert_eq!(
            rows(&document),
            ["A = B * exp(C", "D = E", "F = (G +", "H = I"]
        );
        let problems: Vec<_> = document
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Row(row) => row.problem.as_ref().map(|p| (p.code, p.range.start)),
                _ => None,
            })
            .collect();
        let open = |needle: &str| text.find(needle).unwrap();
        assert_eq!(
            problems,
            [
                ("unclosed_bracket", open("(C")),
                ("unclosed_bracket", open("(G"))
            ]
        );
    }

    #[test]
    fn a_keyed_argument_after_a_comma_continues_the_row() {
        let text = "Outputs\n X = select(cmp=gt,\n   lhs=A,\n   rhs=B)\n Y = A -\n   B\n";
        assert_eq!(
            rows(&read(text)),
            ["X = select(cmp=gt,\n   lhs=A,\n   rhs=B)", "Y = A -\n   B"]
        );
    }

    #[test]
    fn a_comment_is_blanked_and_a_hash_in_a_unit_or_string_is_not_one() {
        let document = read("Inputs\n A = f(\"#1\") [{#}/mL] # é comment\n");
        assert_eq!(document.source.len(), document.clean.len());
        assert_eq!(rows(&document), ["A = f(\"#1\") [{#}/mL]"]);
    }

    #[test]
    fn a_parameter_named_like_a_heading_is_a_row() {
        let document = read("Structural parameters:\n Outputs = 3 [1] real\n Model = 1 [1] real\n");
        assert_eq!(rows(&document).len(), 2);
    }

    #[test]
    fn a_misspelled_heading_still_opens_its_section() {
        let document = read("Strctural parameters\n A = 1 [1] real\n");
        let Item::Heading(line) = &document.items[0] else {
            panic!("no heading")
        };
        assert_eq!(line.heading, Heading::Parameters("structural"));
        assert_eq!(line.problem.as_ref().unwrap().code, "unknown_heading");
    }
}
