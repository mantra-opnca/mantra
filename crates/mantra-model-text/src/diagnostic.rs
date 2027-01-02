//! Findings with the place in the source they are about.

use schemars::JsonSchema;
use serde::Serialize;

/// A half-open range of byte offsets into the source.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, JsonSchema,
)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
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

/// Every code a diagnostic has, with what it means, but for `unread_CLASS`: a warning that nothing
/// reads a declaration of that class.
pub const CODES: &[(&str, &str)] = &[
    ("after_fit", "An `After fit` row names a builder, a file or an input that is not there, or gives it what it does not take."),
    ("ambiguous_name", "An expression reads a bare name that two classes share. Say which: `fixed(CL)`, `individual(CL)`."),
    ("child", "A model a composition names cannot be read, or has an error of its own. The message gives the first."),
    ("compiler", "The compiler refuses the model. The message is its own."),
    ("column", "A figure's column has no values, too many or too few, a value outside its levels, or values from two places."),
    ("composition", "The models cannot be put together as the rows say. The message is that of what puts them together."),
    ("covariance", "A covariance row is not between two effects, or `Other covariances` is not 0."),
    ("covariance_not_stated", "A covariance that will be estimated has no starting value."),
    ("covariate", "A row under `Covariates` is not `NAME imputation = RULE`."),
    ("duplicate_declaration", "A name is declared twice in one class. Both places are given."),
    ("duplicate_derivative", "A state has two equations."),
    ("duplicate_field", "Two rows say the same thing."),
    ("duplicate_model", "There are two `Model` headings."),
    ("duplicate_section", "A section a model has once is given twice."),
    ("csv", "A CSV file a figure names cannot be read: the file, a header or a cell. The message gives the line and the column."),
    ("draft", "The model alone does not compile, and a build of the document expands it before anything else. That build can be made; the model as written cannot."),
    ("extension", "A module that adds to the language cannot be used or read, or what it wrote is not what it registered. The message names the module."),
    ("factor", "A `factor` row has the wrong number of values for its place in the lower triangle."),
    ("fit_not_given", "Note: a figure reads a fit and none was given, so only its columns are checked."),
    ("generated", "A build whose recipe holds what it adds has holds of its own and does not say that it has both, or says so and no recipe holds anything."),
    ("grammar", "The rows can be read, but the declaration they make is not one the grammar takes."),
    ("heading_name", "The name after a heading has a space and no quotes, or the heading takes no name."),
    ("held", "Something to hold is not in the built model, or cannot be held as the row says."),
    ("held_prior", "A build holds a parameter and puts a prior on it. The build, the hold and the prior are all given."),
    (
        "incomplete_heading",
        "A heading lacks the name it needs, or `Observe` or `Layer` lacks what it reads.",
    ),
    ("inherited", "A build names a request where an unnamed one is inherited, and does not say `instead of base`."),
    ("initial", "A starting value is neither a number nor an individual parameter."),
    ("input", "An input is not `covariate(NAME) [unit]`."),
    ("language_version", "The document states a version of the language this MANTRA does not read."),
    ("metadata", "A value under `Package metadata` is not JSON, or gives a name twice."),
    ("misplaced_section", "A section of a model stands in a composition, or one of a composition in a model."),
    ("missing_derivative", "A state has no equation."),
    ("missing_domain", "A parameter does not say which values it may take."),
    ("missing_field", "A section lacks something it needs. The message names the row that gives it."),
    ("missing_unit", "A value has no unit. A parameter without a dimension is `[1]`."),
    ("missing_value", "A parameter has a unit and no starting value."),
    ("name", "A name is not plain and not in quotes."),
    ("no_component", "The model has no component or equations."),
    ("no_endpoint", "The model observes nothing."),
    ("no_heading", "A row stands above the first heading."),
    ("no_model", "There is no `Model` heading."),
    ("not_run", "Note: a build has a recipe, which a check does not run."),
    ("not_a_number", "A number was expected."),
    ("not_a_row", "A line is neither a heading nor a row, or is a row its section does not read."),
    ("plot", "The figure format refuses the figure. The message is its own."),
    ("port", "A connection, an exposure or a shared parameter names what its child does not have. The message lists what it has."),
    ("prior", "A prior cannot be used on the built model. The message is the prior's own check."),
    ("recipe", "A recipe could not be carried out. The message is that of what runs it."),
    ("report", "The fit given for a figure's input cannot be read, or has no such report. The message says why."),
    ("reserved_name", "A section is named `base` or `none`, or a set of settings `default`, which a selection reads as something else."),
    ("resolved_value", "Note: the package stores a value in another form than it was given, such as an SD as a variance."),
    ("setting", "A fit setting has a value it does not take. The message says which it does."),
    ("settings", "Two fit settings that hold cannot stand together, or one needs another. Both are named with where they came from."),
    ("stale_child", "A child is not the model its `Hash` row pins. The message gives the hash it has now."),
    ("structural_zero", "A covariance is given between two groups the structure keeps apart."),
    ("structure", "A `Structure` is neither `dense` nor `blocks (A, B), (C)`."),
    ("structure_not_stated", "A block of two or more effects does not say how they vary together."),
    ("unclosed_bracket", "A bracket is open at the end of a row."),
    ("table", "A table's first line names a column it does not have, or a line has more or fewer cells than that."),
    ("undeclared_name", "Nothing declares the name. It is never taken for a covariate."),
    ("unfinished_row", "A row ends with an operator, a comma or `=`."),
    ("unknown_build", "`Default build` or `Model` names nothing in the document."),
    ("unknown_domain", "The words after a parameter's unit are no domain."),
    ("unknown_field", "The section has no such row. The message lists those it has."),
    ("unknown_heading", "A line looks like a heading and is none."),
    ("unknown_section", "A `Build` row names a section the document does not have."),
    ("unknown_setting", "A row under `Fit settings` is no setting. The message says where it belongs instead, where it has a place."),
    ("unknown_settings", "`Default settings`, a `Build` or the caller names a set of settings the document does not have."),
    ("unknown_word", "A value is not one of the words the row takes."),
    ("unreadable", "A value or an expression cannot be read. The message says where it stopped."),
    ("unselected", "Warning: no build selects a named request or recipe."),
    ("unsupported", "The document says something this version of the language has no form for."),
    ("unverified_unit", "Note: the compiler could not check a unit, usually because a covariate declares none."),
    ("wrong_class", "The name is declared, but as something the row cannot read."),
];

impl Diagnostic {
    /// A diagnostic with no second place and no suggestion yet.
    pub(crate) fn new(
        severity: Severity,
        code: &str,
        range: Range,
        message: impl Into<String>,
    ) -> Self {
        debug_assert!(
            code.starts_with("unread_") || CODES.iter().any(|(known, _)| *known == code),
            "{code} is not in CODES"
        );
        Self {
            code: code.into(),
            severity,
            range,
            message: message.into(),
            related: Vec::new(),
            suggestions: Vec::new(),
        }
    }

    /// An error; `code` is one of [`CODES`].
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
