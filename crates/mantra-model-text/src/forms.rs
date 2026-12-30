//! Readable spellings of the grammar's nested declarations, each one line of a table
//! ([`crate::spellings`]) that says a row's text beside the fragment of the package it means:
//!
//! ```text
//! Transfer = {from:name} -> {to:name} at {rate:name}
//! {"transfers": [{"from": "{from}", "to": "{to}", "rate": "{rate}"}]}
//! ```
//!
//! The same line reads and writes, so the two cannot drift apart. Reading fits the row to each
//! spelling with its key and merges the fragment into the declaration. Writing finds every
//! spelling in a declaration's value; a field some part of which no spelling covers is left to the
//! systematic form, which any row may always use.
//!
//! In a fragment `"{x}"` is the hole `x`, `null` is a field that is not there, `[...]` is an item
//! of a list, and a key ending in `*` names the item: rows giving the same name add to one item.
//! A text `HEADER | KEY = VALUE` is a row under a sub-heading of its section.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::diagnostic::Range;
use crate::kinds::{Kind, Kinds};
use crate::rows::Names;
use crate::syntax::{pieces, string_end, trim, unit_end};
use crate::vocabulary::nearest;

/// A piece of a spelling's text.
#[derive(Debug, Clone)]
pub(crate) enum Piece {
    /// Fixed words and marks, with the text they are written as.
    Words { raw: String, words: Vec<String> },
    /// A place a value goes, `{name:kind}` in the table.
    Hole { name: String, kind: Kind },
}

/// One spelling.
#[derive(Debug)]
pub(crate) struct Form {
    /// The sub-heading the row stands under.
    pub header: Option<Vec<Piece>>,
    /// The left of the `=`.
    pub key: Vec<Piece>,
    /// The right of the `=`; none for a row without one.
    pub value: Option<Vec<Piece>>,
    /// The fragment of the package the row means.
    says: Value,
}

/// Why a text is not what a spelling takes there.
#[derive(Debug, Clone)]
pub(crate) struct Fault {
    pub code: &'static str,
    pub range: Range,
    pub message: String,
    pub suggestions: Vec<String>,
    /// Whether the message is an expression reader's, whose undeclared names are looked up.
    pub expression: bool,
}

impl Fault {
    /// A fault with no suggestion. An empty `code` is reported as `unreadable`.
    pub fn new(code: &'static str, range: Range, message: impl Into<String>) -> Self {
        Self {
            code,
            range,
            message: message.into(),
            suggestions: Vec::new(),
            expression: false,
        }
    }
}

/// What the holes of a row hold.
pub(crate) type Bound = Vec<(String, Value, Range)>;

/// What came of looking a row up in a table.
pub(crate) enum Read<'f> {
    /// No spelling has this key.
    NoKey,
    /// A spelling has this key and none takes the value.
    Fault(Fault),
    /// The spelling that fits, with what its holes hold.
    Row(&'f Form, Bound),
}

/// A row as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Line {
    pub header: Option<String>,
    pub key: String,
    pub value: Option<String>,
}

/// A character that joins its neighbours into one word.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '.'
}

/// The words and marks of a fixed text.
fn words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let mut fresh = true;
        for c in word.chars() {
            let joins = !fresh
                && out.last().is_some_and(|last| {
                    is_word_char(c) && last.ends_with(is_word_char) || last == "-" && c == '>'
                });
            if joins {
                out.last_mut().expect("a word").push(c);
            } else {
                out.push(c.into());
            }
            fresh = false;
        }
    }
    out
}

/// A spelling's text as pieces.
fn template(text: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let open = rest.find('{').unwrap_or(rest.len());
        if open > 0 {
            out.push(Piece::Words {
                raw: rest[..open].into(),
                words: words(&rest[..open]),
            });
        }
        if open == rest.len() {
            break;
        }
        let close = open + rest[open..].find('}').expect("a hole is closed");
        let (name, kind) = rest[open + 1..close].split_once(':').expect("name:kind");
        out.push(Piece::Hole {
            name: name.into(),
            kind: Kind::of(kind),
        });
        rest = &rest[close + 1..];
    }
    out.retain(|p| !matches!(p, Piece::Words { words, .. } if words.is_empty()) || out_is_gap(p));
    out
}

/// A space between two holes is kept: it is what is written there.
fn out_is_gap(piece: &Piece) -> bool {
    matches!(piece, Piece::Words { raw, .. } if !raw.is_empty())
}

impl Form {
    /// A row's spelling: `HEADER | KEY = VALUE`, without a header or a value where it has none.
    pub fn row(text: &str, says: &str) -> Self {
        let (header, row) = match text.split_once(" | ") {
            Some((header, row)) => (Some(template(header)), row),
            None => (None, text),
        };
        let (key, value) = match row.split_once(" = ") {
            Some((key, value)) => (key, Some(template(value))),
            None => (row, None),
        };
        Self {
            header,
            key: template(key),
            value,
            says: serde_json::from_str(says).unwrap_or_else(|e| panic!("{says}: {e}")),
        }
    }

    /// A phrase inside a row's value.
    pub fn phrase(text: &str, says: &str) -> Self {
        Self {
            header: None,
            key: Vec::new(),
            value: Some(template(text)),
            says: serde_json::from_str(says).unwrap_or_else(|e| panic!("{says}: {e}")),
        }
    }

    /// Whether the spelling gives the field `name`, at any depth.
    pub fn gives(&self, name: &str) -> bool {
        fn holds(says: &Value, name: &str) -> bool {
            match says {
                Value::Object(map) => map.iter().any(|(key, inside)| {
                    key.trim_end_matches('*') == name && !inside.is_null() || holds(inside, name)
                }),
                Value::Array(items) => items.iter().any(|i| holds(i, name)),
                _ => false,
            }
        }
        holds(&self.says, name)
    }

    /// What a person writes to give it: its key, or the sub-heading it stands under.
    pub fn title(&self) -> String {
        shown(self.header.as_ref().unwrap_or(&self.key))
    }

    /// Whether a key given twice is a mistake: it names something, or gives no list item.
    pub fn is_keyed(&self) -> bool {
        self.key.iter().any(|p| matches!(p, Piece::Hole { .. }))
            || !self.says.to_string().contains('[')
    }
}

/// How a template reads to a person: each hole as what goes there.
pub(crate) fn shown(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Words { raw, .. } => raw.clone(),
            Piece::Hole { kind, .. } => kind.shown().to_string(),
        })
        .collect()
}

// ---- fitting a text to a spelling -----------------------------------------------------------

/// The end of `words` read at `at`, whatever their case and the space between them.
pub(crate) fn eat(text: &str, at: usize, end: usize, words: &[String]) -> Option<usize> {
    let mut i = at;
    for (n, word) in words.iter().enumerate() {
        let rest = &text[i..end];
        let skip = |c: char| c.is_whitespace() || n > 0 && c == '-' && !word.starts_with('-');
        i += rest.len() - rest.trim_start_matches(skip).len();
        let rest = &text[i..end];
        let found = rest.get(..word.len())?;
        if !found.eq_ignore_ascii_case(word) {
            return None;
        }
        if word.starts_with(is_word_char)
            && (text[..i].ends_with(is_word_char) || rest[word.len()..].starts_with(is_word_char))
        {
            return None;
        }
        i += word.len();
    }
    Some(i)
}

/// Every position of `range` outside brackets, strings and units, with whether a unit begins there.
pub(crate) fn top_level(text: &str, range: Range) -> Vec<(usize, bool)> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut i = range.start;
    while i < range.end {
        let c = text[i..].chars().next().expect("a character starts here");
        let unit = (c == '[')
            .then(|| unit_end(text, i))
            .flatten()
            .filter(|end| *end <= range.end);
        if depth == 0 {
            out.push((i, unit.is_some()));
        }
        if let Some(end) = unit {
            i = end;
            continue;
        }
        match c {
            '"' => {
                i = string_end(text, i).min(range.end);
                continue;
            }
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += c.len_utf8();
    }
    out
}

/// The ranges of a text's holes, or how many fixed pieces fitted before it did not.
fn fit<'p>(
    pieces_of: &'p [Piece],
    text: &str,
    range: Range,
) -> Result<Vec<(&'p str, &'p Kind, Range)>, usize> {
    let skip_space =
        |i: usize| i + (text[i..range.end].len() - text[i..range.end].trim_start().len());
    let mut out = Vec::new();
    let mut at = range.start;
    let mut fitted = 0;
    // A space between holes is no fixed text.
    let solid: Vec<&Piece> = pieces_of
        .iter()
        .filter(|p| !matches!(p, Piece::Words { words, .. } if words.is_empty()))
        .collect();
    for (n, piece) in solid.iter().enumerate() {
        match piece {
            Piece::Words { words, .. } => {
                at = eat(text, at, range.end, words).ok_or(fitted)?;
                fitted += 1;
            }
            Piece::Hole { name, kind } => {
                at = skip_space(at);
                let inside = Range::new(at, range.end);
                let end = match solid.get(n + 1) {
                    _ if *kind == Kind::Unit => unit_end(text, at)
                        .filter(|e| *e <= range.end && text[at..].starts_with('[')),
                    None => Some(range.end),
                    Some(Piece::Words { words, .. }) => top_level(text, inside)
                        .into_iter()
                        .map(|(i, _)| i)
                        .find(|i| *i > at && eat(text, *i, range.end, words).is_some()),
                    Some(Piece::Hole {
                        kind: Kind::Unit, ..
                    }) => top_level(text, inside)
                        .into_iter()
                        .find(|(i, unit)| *i > at && *unit)
                        .map(|(i, _)| i),
                    Some(Piece::Hole { .. }) => pieces(text, inside).first().map(|r| r.end),
                };
                let hole = trim(text, Range::new(at, end.ok_or(fitted)?));
                if hole.start == hole.end {
                    return Err(fitted);
                }
                out.push((name.as_str(), kind, hole));
                at = end.expect("the hole ends");
            }
        }
    }
    if skip_space(at) == range.end {
        Ok(out)
    } else {
        Err(fitted)
    }
}

/// The holes of a text read by their kinds.
fn read_holes(
    pieces: &[Piece],
    text: &str,
    range: Range,
    names: &Names,
) -> Result<Bound, (usize, Option<Fault>)> {
    let kinds = Kinds { text, names };
    fit(pieces, text, range)
        .map_err(|fitted| (fitted, None))?
        .into_iter()
        .map(|(name, kind, hole)| Ok((name.to_string(), kinds.read(kind, hole)?, hole)))
        .collect::<Result<Bound, Fault>>()
        .map_err(|fault| (usize::MAX, Some(fault)))
}

/// Reads a row under the sub-heading `header` by the spellings of `table`.
pub(crate) fn read_row<'f>(
    table: &'f [Form],
    text: &str,
    header: Option<Range>,
    key: Range,
    value: Option<Range>,
    names: &Names,
) -> Read<'f> {
    let mut candidates: Vec<(&Form, Bound)> = Vec::new();
    for form in table {
        let above = match (&form.header, header) {
            (None, None) => Ok(Vec::new()),
            (Some(pieces), Some(range)) => read_holes(pieces, text, range, names),
            _ => continue,
        };
        let own = read_holes(&form.key, text, key, names);
        if let (Ok(mut bound), Ok(own)) = (above, own) {
            bound.extend(own);
            candidates.push((form, bound));
        }
    }
    if candidates.is_empty() {
        return Read::NoKey;
    }
    let Some(value) = value else {
        return match candidates.into_iter().find(|(f, _)| f.value.is_none()) {
            Some((form, bound)) => Read::Row(form, bound),
            None => Read::NoKey,
        };
    };
    let candidates: Vec<(&Form, Bound)> = candidates
        .into_iter()
        .filter(|(f, _)| f.value.is_some())
        .collect();
    let forms: Vec<&Form> = candidates.iter().map(|(f, _)| *f).collect();
    match read_value(&forms, text, value, names) {
        Ok((n, own)) => {
            let (form, mut bound) = candidates.into_iter().nth(n).expect("a candidate");
            bound.extend(own);
            Read::Row(form, bound)
        }
        Err(Some(fault)) => Read::Fault(fault),
        Err(None) => Read::NoKey,
    }
}

/// The first of `forms` whose value fits, or why the nearest does not.
fn read_value(
    forms: &[&Form],
    text: &str,
    range: Range,
    names: &Names,
) -> Result<(usize, Bound), Option<Fault>> {
    let mut best: Option<Fault> = None;
    for (n, form) in forms.iter().enumerate() {
        match read_holes(form.value.as_deref().unwrap_or(&[]), text, range, names) {
            Ok(bound) => return Ok((n, bound)),
            // A row whose fixed words all fit says which spelling was meant.
            Err((_, Some(fault))) => {
                let fixed = |f: &&Form| {
                    f.value
                        .iter()
                        .flatten()
                        .any(|p| matches!(p, Piece::Words { words, .. } if !words.is_empty()))
                };
                if best.is_none() || fixed(&forms[n]) && !best_is_fixed(&best) {
                    best = Some(Fault {
                        code: if fault.code.is_empty() {
                            "unreadable"
                        } else {
                            fault.code
                        },
                        ..fault
                    });
                }
            }
            Err((_, None)) => {}
        }
    }
    if best.is_some() || forms.is_empty() {
        return Err(best);
    }
    let mut options: Vec<String> = Vec::new();
    for form in forms {
        let option = shown(form.value.as_deref().unwrap_or(&[]));
        if !options.contains(&option) {
            options.push(option);
        }
    }
    let typed = range.text(text);
    let list: Vec<String> = options.iter().map(|o| format!("`{o}`")).collect();
    let expected = match list.as_slice() {
        [only] => format!("write {only}"),
        many => format!("write one of {}", many.join(", ")),
    };
    let mut fault = Fault::new(
        "unknown_word",
        range,
        format!("`{typed}` is not read here; {expected}"),
    );
    let plain = options
        .iter()
        .filter(|o| !o.chars().any(char::is_uppercase));
    fault.suggestions = nearest(typed, plain.map(String::as_str));
    Err(Some(fault))
}

/// Whether the fault kept so far names a word that was nearly right, which no other improves on.
fn best_is_fixed(best: &Option<Fault>) -> bool {
    best.as_ref().is_some_and(|f| f.code == "unknown_word")
}

/// Reads a phrase by the spellings of `table`, as a value of its own.
pub(crate) fn read_phrase(
    table: &[Form],
    text: &str,
    range: Range,
    names: &Names,
) -> Result<Value, Fault> {
    let forms: Vec<&Form> = table.iter().collect();
    let (n, bound) = read_value(&forms, text, range, names)
        .map_err(|f| f.unwrap_or_else(|| Fault::new("unreadable", range, "a value is missing")))?;
    let mut out = Value::Null;
    merge(&mut out, &forms[n].says, &bound, "", &mut Vec::new())
        .map_err(|_| Fault::new("unreadable", range, "this is said twice"))?;
    Ok(out)
}

// ---- a fragment into a declaration ----------------------------------------------------------

/// The hole a string of a fragment is.
fn hole(text: &str) -> Option<&str> {
    text.strip_prefix('{')?.strip_suffix('}')
}

/// What the hole `name` holds.
fn bound<'b>(bound: &'b Bound, name: &str) -> &'b (String, Value, Range) {
    bound
        .iter()
        .find(|(n, _, _)| n == name)
        .unwrap_or_else(|| panic!("a spelling has no hole {name}"))
}

/// The key of a fragment's item that names it, with its hole.
fn naming(item: &Value) -> Option<(&str, &str)> {
    item.as_object()?
        .iter()
        .find_map(|(key, v)| Some((key.strip_suffix('*')?, hole(v.as_str()?)?)))
}

/// Adds a row's fragment to a declaration, with where each part was written. The error is the
/// path of something given already.
pub(crate) fn merge(
    into: &mut Value,
    says: &Value,
    b: &Bound,
    path: &str,
    places: &mut Vec<(String, Range)>,
) -> Result<(), String> {
    match says {
        Value::Object(fragment) => {
            if into.is_null() {
                *into = json!({});
            }
            let Some(object) = into.as_object_mut() else {
                return Err(path.into());
            };
            for (key, part) in fragment.iter().filter(|(_, part)| !part.is_null()) {
                let named = key.strip_suffix('*');
                let key = named.unwrap_or(key);
                let key = hole(key).map_or(key, |h| bound(b, h).1.as_str().unwrap_or_default());
                let at = join(path, key);
                let slot = object.entry(key).or_insert(Value::Null);
                if let (Some(_), Some(name)) = (named, part.as_str().and_then(hole)) {
                    let (_, value, range) = bound(b, name);
                    *slot = value.clone();
                    places.push((at, *range));
                } else {
                    merge(slot, part, b, &at, places)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            if into.is_null() {
                *into = json!([]);
                if items.is_empty() {
                    return Ok(());
                }
            }
            let (Some(list), Some(item)) = (into.as_array_mut(), items.first()) else {
                return Err(path.into());
            };
            let known = naming(item).and_then(|(key, name)| {
                let value = &bound(b, name).1;
                list.iter().position(|x| x[key] == *value)
            });
            let index = known.unwrap_or_else(|| {
                list.push(Value::Null);
                list.len() - 1
            });
            merge(
                &mut list[index],
                item,
                b,
                &format!("{path}[{index}]"),
                places,
            )
        }
        Value::String(text) if hole(text).is_some() => {
            let (_, value, range) = bound(b, hole(text).expect("a hole"));
            if !into.is_null() {
                return Err(path.into());
            }
            *into = value.clone();
            places.push((path.into(), *range));
            Ok(())
        }
        literal => {
            if !into.is_null() && !same(into, literal) {
                return Err(path.into());
            }
            *into = literal.clone();
            Ok(())
        }
    }
}

impl Form {
    /// Merges what the row means into the declaration at `path`, with the place of each path it
    /// gives. The error is the path another row has already given.
    pub fn add(
        &self,
        into: &mut Value,
        b: &Bound,
        path: &str,
        places: &mut Vec<(String, Range)>,
    ) -> Result<(), String> {
        merge(into, &self.says, b, path, places)
    }
}

/// The path of `key` inside `path`.
fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.into()
    } else {
        format!("{path}.{key}")
    }
}

/// Whether two values are one, `1` and `1.0` alike.
pub(crate) fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            x.as_f64().map(f64::to_bits) == y.as_f64().map(f64::to_bits)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

// ---- a declaration into rows ----------------------------------------------------------------

/// A spelling found in a value.
#[derive(Debug, Clone, Default)]
struct Found {
    /// What fills the spelling's holes.
    holes: Vec<(String, Value)>,
    /// The paths it says, with whether another row may say them too.
    says: Vec<(String, bool)>,
    /// The positions of the list items it is about.
    index: Vec<usize>,
}

/// Whether a value is one the grammar leaves out of a package.
fn is_absent(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => true,
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

/// Every way the fragment `says` is found in `value`.
fn find(says: &Value, value: &Value, path: &str) -> Vec<Found> {
    let one = |holes: Vec<(String, Value)>, again: bool| {
        vec![Found {
            holes,
            says: vec![(path.to_string(), again)],
            index: Vec::new(),
        }]
    };
    match says {
        Value::Null if value.is_null() => vec![Found::default()],
        // An empty list or a `false` the grammar writes out: read back, its absence is the same.
        Value::Null if is_absent(value) => one(Vec::new(), true),
        Value::Null => Vec::new(),
        Value::Object(fragment) if fragment.is_empty() => {
            let Some(inside) = value.as_object() else {
                return Vec::new();
            };
            // That an object is there says nothing of what is in it.
            let mut found = one(Vec::new(), true);
            if !inside.is_empty() {
                found[0].says[0].0.push_str("{}");
            }
            found
        }
        Value::Object(fragment) => {
            let Some(object) = value.as_object() else {
                return Vec::new();
            };
            let mut all = vec![Found::default()];
            for (key, part) in fragment {
                let named = key.strip_suffix('*');
                let key = named.unwrap_or(key);
                let mut found = Vec::new();
                if let Some(name) = hole(key) {
                    for (entry, inside) in object {
                        for mut f in find(part, inside, &join(path, entry)) {
                            f.holes.push((name.into(), json!(entry)));
                            found.push(f);
                        }
                    }
                } else {
                    let inside = object.get(key).unwrap_or(&Value::Null);
                    found = find(part, inside, &join(path, key));
                    if named.is_some() {
                        for f in &mut found {
                            f.says.iter_mut().for_each(|(_, again)| *again = true);
                        }
                    }
                }
                all = all
                    .iter()
                    .flat_map(|a| {
                        found.iter().map(|f| {
                            let mut a = a.clone();
                            a.holes.extend(f.holes.iter().cloned());
                            a.says.extend(f.says.iter().cloned());
                            a.index.extend(f.index.iter().copied());
                            a
                        })
                    })
                    .collect();
            }
            all
        }
        Value::Array(items) => {
            let (Some(list), Some(item)) = (value.as_array(), items.first()) else {
                let empty = items.is_empty() && value.as_array().is_some_and(Vec::is_empty);
                return if empty {
                    one(Vec::new(), true)
                } else {
                    Vec::new()
                };
            };
            list.iter()
                .enumerate()
                .flat_map(|(i, inside)| {
                    let mut found = find(item, inside, &format!("{path}[{i}]"));
                    found.iter_mut().for_each(|f| f.index.insert(0, i));
                    found
                })
                .collect()
        }
        Value::String(text) if hole(text).is_some() => {
            if value.is_null() {
                return Vec::new();
            }
            let name = hole(text).expect("a hole").to_string();
            one(vec![(name, value.clone())], false)
        }
        literal if same(literal, value) => one(Vec::new(), true),
        _ => Vec::new(),
    }
}

/// The paths of everything a value says.
fn said(value: &Value, path: &str, out: &mut Vec<String>) {
    match value {
        Value::Null => {}
        Value::Array(items) if !items.is_empty() => {
            for (i, item) in items.iter().enumerate() {
                said(item, &format!("{path}[{i}]"), out);
            }
        }
        Value::Object(map) if !map.is_empty() => {
            for (key, item) in map {
                said(item, &join(path, key), out);
            }
        }
        _ => out.push(path.into()),
    }
}

/// Whether `part` is `whole` or a path inside it.
fn covers(whole: &str, part: &str) -> bool {
    part.strip_prefix(whole)
        .is_some_and(|rest| whole.is_empty() || rest.is_empty() || rest.starts_with(['.', '[']))
}

/// The field of the declaration a path is in.
fn first_field(path: &str) -> &str {
    path.split(['.', '[', '{']).next().unwrap_or(path)
}

/// The text of a template with its holes filled, or none where a value has no such spelling.
fn fill(pieces: &[Piece], holes: &[(String, Value)], names: &Names) -> Option<String> {
    let mut out = String::new();
    for piece in pieces {
        match piece {
            Piece::Words { raw, .. } => out.push_str(raw),
            Piece::Hole { name, kind } => {
                let value = &holes.iter().find(|(n, _)| n == name)?.1;
                let text = kind.write(value, names)?;
                // Held to its own reader, so a text that would be read as something else is not used.
                let whole = Range::new(0, text.len());
                let kinds = Kinds { text: &text, names };
                let again = kinds.read(kind, whole).ok()?;
                if !same(&again, value) {
                    return None;
                }
                out.push_str(&text);
            }
        }
    }
    Some(out)
}

/// The rows the spellings of `table` give for `value`, and the fields they do not say in full.
pub(crate) fn write_rows(
    table: &[Form],
    value: &Value,
    names: &Names,
) -> (Vec<Line>, BTreeSet<String>) {
    struct Out {
        rank: usize,
        list: Option<String>,
        found: Found,
        line: Line,
    }
    let mut out: Vec<Out> = Vec::new();
    let mut spoken: Vec<String> = Vec::new();
    for (rank, form) in table.iter().enumerate() {
        for found in find(&form.says, value, "") {
            let taken = |(p, again): &(String, bool)| {
                !again && spoken.iter().any(|s| covers(s, p) || covers(p, s))
            };
            if found.says.iter().any(taken) || found.says.iter().all(|(p, _)| spoken.contains(p)) {
                continue;
            }
            let text = |pieces: &[Piece]| fill(pieces, &found.holes, names);
            let header = form.header.as_deref().map(text);
            let value = form.value.as_deref().map(text);
            let (Some(key), false) = (text(&form.key), header == Some(None) || value == Some(None))
            else {
                continue;
            };
            spoken.extend(found.says.iter().map(|(p, _)| p.clone()));
            let list = found
                .says
                .iter()
                .find_map(|(p, _)| p.find('[').map(|i| p[..i].to_string()));
            out.push(Out {
                rank,
                list,
                line: Line {
                    header: header.flatten(),
                    key,
                    value: value.flatten(),
                },
                found,
            });
        }
    }
    let mut all = Vec::new();
    said(value, "", &mut all);
    let left: BTreeSet<String> = all
        .iter()
        .filter(|p| !spoken.iter().any(|s| covers(s, p)))
        .map(|p| first_field(p).to_string())
        .collect();
    out.retain(|o| {
        !o.found
            .says
            .iter()
            .any(|(p, _)| left.contains(first_field(p)))
    });
    // Rows about one list keep its order; everything else keeps the table's.
    let ranks: Vec<usize> = out
        .iter()
        .map(|o| {
            let head = o.line.header.is_some();
            out.iter()
                .filter(|p| p.list == o.list && p.line.header.is_some() == head)
                .filter(|_| o.list.is_some())
                .map(|p| p.rank)
                .min()
                .unwrap_or(o.rank)
        })
        .collect();
    let mut order: Vec<usize> = (0..out.len()).collect();
    order.sort_by_key(|i| {
        let o = &out[*i];
        (
            o.line.header.is_some(),
            ranks[*i],
            o.found.index.clone(),
            o.rank,
        )
    });
    (
        order.into_iter().map(|i| out[i].line.clone()).collect(),
        left,
    )
}

/// A phrase that says all of `value`.
pub(crate) fn write_phrase(table: &[Form], value: &Value, names: &Names) -> Option<String> {
    let mut all = Vec::new();
    said(value, "", &mut all);
    table.iter().find_map(|form| {
        find(&form.says, value, "").into_iter().find_map(|found| {
            all.iter()
                .all(|p| found.says.iter().any(|(s, _)| covers(s, p)))
                .then(|| fill(form.value.as_deref().unwrap_or(&[]), &found.holes, names))
                .flatten()
        })
    })
}

/// A row of a spelling with an example in each hole.
#[cfg(test)]
pub(crate) fn sample(form: &Form) -> Line {
    let text = |pieces: &Vec<Piece>| -> String {
        pieces
            .iter()
            .map(|p| match p {
                Piece::Words { raw, .. } => raw.clone(),
                Piece::Hole { kind, .. } => kind.sample(),
            })
            .collect()
    };
    Line {
        header: form.header.as_ref().map(text),
        key: text(&form.key),
        value: form.value.as_ref().map(text),
    }
}

#[cfg(test)]
impl Form {
    pub fn says(&self) -> &Value {
        &self.says
    }
}
