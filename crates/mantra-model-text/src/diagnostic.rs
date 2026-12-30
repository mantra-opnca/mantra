//! Findings with the place in the source they are about.

use serde::Serialize;

/// A half-open range of byte offsets into the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Range {
    pub start: usize,
    pub end: usize,
}

impl Range {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub fn text<'s>(&self, source: &'s str) -> &'s str {
        &source[self.start..self.end]
    }
}

/// A line and a column, both from 1, the column in characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Position {
    pub line: usize,
    pub column: usize,
}

impl Position {
    pub fn of(source: &str, offset: usize) -> Self {
        let before = &source[..offset.min(source.len())];
        let start = before.rfind('\n').map_or(0, |i| i + 1);
        Self {
            line: before.matches('\n').count() + 1,
            column: before[start..].chars().count() + 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The document is no model until this is repaired.
    Error,
    /// The document is a model, and this is probably not what was meant.
    Warning,
    /// Something to know: a unit nothing could verify, a value a shorthand resolved to.
    Note,
}

/// Another place the finding is about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Related {
    pub range: Range,
    pub message: String,
}

/// A replacement that would repair the finding. The choice is the author's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Suggestion {
    pub range: Range,
    pub replacement: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    /// A stable word for the kind of finding (`undeclared_name`, `wrong_class`, `compiler`, ...).
    pub code: String,
    pub severity: Severity,
    pub range: Range,
    pub message: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub related: Vec<Related>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suggestions: Vec<Suggestion>,
}

impl Diagnostic {
    /// A diagnostic with no second place and no suggestion yet.
    pub(crate) fn new(
        severity: Severity,
        code: &str,
        range: Range,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity,
            range,
            message: message.into(),
            related: Vec::new(),
            suggestions: Vec::new(),
        }
    }

    /// An error; `code` is one of those `docs/model-text.md` lists.
    pub(crate) fn error(code: &str, range: Range, message: impl Into<String>) -> Self {
        Self::new(Severity::Error, code, range, message)
    }

    /// Adds another place the message is about, such as a first declaration.
    pub(crate) fn related(mut self, range: Range, message: impl Into<String>) -> Self {
        self.related.push(Related {
            range,
            message: message.into(),
        });
        self
    }

    /// Adds a repair: `replacement` in place of `range`.
    pub(crate) fn suggest(mut self, range: Range, replacement: impl Into<String>) -> Self {
        self.suggestions.push(Suggestion {
            range,
            replacement: replacement.into(),
        });
        self
    }

    /// The finding as a terminal shows it: the place, the line with the range underlined, the
    /// message, and the other places it names.
    pub fn render(&self, name: &str, source: &str) -> String {
        let at = Position::of(source, self.range.start);
        let line_start = source[..self.range.start].rfind('\n').map_or(0, |i| i + 1);
        let line_end = source[line_start..]
            .find('\n')
            .map_or(source.len(), |i| line_start + i);
        let word = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        let line = &source[line_start..line_end];
        // The gap under the text keeps the line's own tabs, so the underline sits under it.
        let gap: String = source[line_start..self.range.start]
            .chars()
            .map(|c| if c == '\t' { '\t' } else { ' ' })
            .collect();
        let marked = &source[self.range.start..self.range.end.min(line_end).max(self.range.start)];
        let mut out = format!(
            "{name}:{}:{}: {word} [{}]\n    {line}\n    {gap}{}\n    {}\n",
            at.line,
            at.column,
            self.code,
            "^".repeat(marked.chars().count().max(1)),
            self.message.replace('\n', "\n    "),
        );
        for related in &self.related {
            let line = Position::of(source, related.range.start).line;
            out.push_str(&format!("    {} (line {line})\n", related.message));
        }
        if !self.suggestions.is_empty() {
            let words: Vec<&str> = self
                .suggestions
                .iter()
                .map(|s| s.replacement.as_str())
                .collect();
            out.push_str(&format!("    could be: {}\n", words.join(", ")));
        }
        out
    }
}
