//! The first pass: headings with their rows, and every name they declare.

use mantra_authoring::expression_text::TextError;

use super::{split_unit, Assembler, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::rows;
use crate::syntax::{
    is_connect_row, is_dose_row, is_group_row, is_keyword_row, is_state_row, is_use_row,
    near_group, pieces, trim, Document, HeadingLine, Item, Row,
};
use crate::vocabulary::{normal, Accessory, Heading};

/// Whether a section's rows may stand under sub-headings.
fn has_groups(section: Option<&Section>) -> bool {
    section.is_some_and(|s| {
        matches!(
            s.line.heading,
            Heading::Observe
                | Heading::Declaration(_)
                | Heading::Exposure
                | Heading::Accessory(Accessory::ExpandModel)
        )
    })
}

/// Whether a section may declare states and say where a dose goes. A `Component` may turn out to
/// be a closed form, which its own reader finds out.
fn has_states(section: Option<&Section>) -> bool {
    section.is_some_and(|s| {
        matches!(
            s.line.heading,
            Heading::DifferentialEquations | Heading::Component
        )
    })
}

/// The key of the row that names the settings in force where nothing else does.
pub(super) const DEFAULT_SETTINGS: &str = "default settings";

/// What a `State` or `Dose into` row is told where it cannot be read.
pub(super) const STATES_ELSEWHERE: &str =
    "`State` and `Dose into` rows belong under `Differential equations NAME`";

impl<'d> Assembler<'d> {
    /// Puts each row under the heading above it, reporting the lines that are neither. What is
    /// wrong in a section beside the model is kept apart: the model stands without it.
    pub(super) fn sections(&mut self, document: &'d Document) -> Vec<Section<'d>> {
        let mut out: Vec<Section<'d>> = Vec::new();
        let composed = document
            .items
            .iter()
            .any(|i| matches!(i, Item::Heading(line) if line.heading == Heading::Composition));
        for item in &document.items {
            let before = self.diagnostics.len();
            match item {
                Item::Blank | Item::Comment(_) => {}
                Item::Heading(line) => out.push(self.section(line)),
                Item::Row(row) => {
                    if let Some(problem) = &row.problem {
                        self.error(problem.code, problem.range, &problem.message);
                    }
                    if out.is_empty() && self.is_default(row) {
                        self.preamble.push(row);
                        continue;
                    }
                    match self.out_of_place(row, out.last(), composed) {
                        Some(diagnostic) => self.report(diagnostic),
                        None if self.is_loose(row, out.last()) => {}
                        None => out.last_mut().expect("a heading above").rows.push(row),
                    }
                }
            }
            let beside = |s: &Section| s.line.heading.is_beside_the_model();
            if out.last().is_some_and(beside) {
                let found = self.diagnostics.split_off(before);
                self.aside.extend(found);
            }
        }
        out
    }

    /// `Default build = NAME` or `Default settings = NAME`, which stand above the first heading.
    fn is_default(&self, row: &Row) -> bool {
        let key = normal(row.key.text(self.clean));
        row.value.is_some() && ["default build", DEFAULT_SETTINGS].contains(&key.as_str())
    }

    /// A heading as a section with no rows yet.
    fn section(&mut self, line: &'d HeadingLine) -> Section<'d> {
        if let Some(problem) = &line.problem {
            let mut diagnostic = Diagnostic::error(problem.code, problem.range, &problem.message);
            if let Some((range, text)) = &problem.replacement {
                diagnostic = diagnostic.suggest(*range, text);
            }
            self.report(diagnostic);
        }
        let id = line.id.and_then(|range| match line.heading {
            // A model's id is a label no expression reads.
            Heading::Model | Heading::Composition if !range.text(self.clean).starts_with('"') => {
                Some(range.text(self.clean).to_string())
            }
            _ => self.name(range),
        });
        Section {
            line,
            id,
            rows: Vec::new(),
        }
    }

    /// Whether a line with no `=` is one the section above it cannot read.
    fn is_loose(&self, row: &Row, above: Option<&Section>) -> bool {
        let text = row.range.text(self.clean);
        row.value.is_none() && (!is_keyword_row(text) || is_group_row(text) && !has_groups(above))
    }

    /// Why a row cannot stand where it does; nothing for a loose line already reported as one
    /// that breaks off.
    fn out_of_place(
        &self,
        row: &Row,
        above: Option<&Section>,
        composed: bool,
    ) -> Option<Diagnostic> {
        let text = row.range.text(self.clean);
        let error = |code, message| Some(Diagnostic::error(code, row.range, message));
        if self.is_loose(row, above) {
            if row.problem.is_some() {
                return None;
            }
            let diagnostic = Diagnostic::error(
                "not_a_row",
                row.range,
                "neither a heading nor a row; a row is written `name = value`",
            );
            return Some(match near_group(text).filter(|_| has_groups(above)) {
                Some(near) => diagnostic.suggest(row.range, near),
                None => diagnostic,
            });
        }
        if row.key.start == row.key.end {
            return error("not_a_row", "a name goes before the `=`");
        }
        if row.value.is_none() && is_use_row(text) {
            return error("extension", "extensions are not read here");
        }
        let connects = row.value.is_none() && is_connect_row(text);
        if connects && !composed {
            let message = "`Connect` rows belong in a document that begins with `Composition NAME`";
            return error("not_a_row", message);
        }
        let states = is_state_row(text) || is_dose_row(text) && !composed;
        if row.value.is_none() && states && !has_states(above) {
            return error("not_a_row", STATES_ELSEWHERE);
        }
        if above.is_none() {
            return error("no_heading", "a row needs a heading above it");
        }
        None
    }

    /// Declares every name, in the order written.
    pub(super) fn collect(&mut self, sections: &[Section<'d>]) {
        for section in sections {
            let class = match section.line.heading {
                Heading::Model => Some("model"),
                Heading::SubjectVariability | Heading::Variability => Some("block"),
                Heading::Component | Heading::DifferentialEquations => Some("component"),
                Heading::Observe => Some("endpoint"),
                Heading::Declaration(d) if d.id => Some(d.key),
                _ => None,
            };
            if let (Some(class), Some(id)) = (class, &section.id) {
                let range = section.line.id.unwrap_or(section.line.range);
                self.declare(class, id, range);
            }
            for row in &section.rows {
                self.collect_row(section, row);
            }
        }
    }

    /// Declares the names one row gives, by the heading it is under.
    fn collect_row(&mut self, section: &Section<'d>, row: &Row) {
        match section.line.heading {
            Heading::Parameters(role) => {
                if let Some(id) = self.declare_key("parameter", row) {
                    if role == "residual" {
                        self.names.residuals.insert(id.clone());
                    }
                    self.names.parameters.insert(id);
                }
            }
            Heading::IndividualParameters => {
                let id = self.declare_key("individual", row);
                self.names.individuals.extend(id);
            }
            Heading::Outputs => {
                self.declare_key("output", row);
            }
            Heading::Inputs => {
                self.declare_key("input", row);
                if let Some((covariate, range)) = self.input_covariate(row) {
                    self.names.covariates.insert(covariate.clone());
                    if !self.is_declared("covariate", &covariate) {
                        self.declare("covariate", &covariate, range);
                    }
                }
            }
            Heading::Covariates => {
                let id = pieces(self.clean, row.key).first().copied();
                let id = id.and_then(|r| rows::name(r.text(self.clean)).ok());
                self.names.covariates.extend(id);
            }
            Heading::SubjectVariability | Heading::Variability => self.collect_effects(row),
            Heading::DifferentialEquations => self.collect_states(row),
            Heading::Declaration(d) if d.key == "population_mixture" => {
                self.collect_classes(section, row);
            }
            Heading::Declaration(d) if d.key == "spatial_fields" => {
                self.names.states.extend(section.id.clone());
                let key = normal(row.key.text(self.clean));
                let ids = match (key.as_str(), row.value) {
                    ("coordinate", Some(id)) => self.readable(id),
                    _ => self.ids_in(row, "coordinate"),
                };
                self.names.individuals.extend(ids);
            }
            _ => {}
        }
    }

    /// Declares a row's key as a name of `class`.
    fn declare_key(&mut self, class: &'static str, row: &Row) -> Option<String> {
        let id = self.name(row.key)?;
        self.declare(class, &id, row.key);
        Some(id)
    }

    /// The random effects a block's row names: `variance ETA_CL`, `Effects = ETA_CL, ETA_V`.
    fn collect_effects(&mut self, row: &Row) {
        let words = pieces(self.clean, row.key);
        let form = words.first().map(|w| normal(w.text(self.clean)));
        let names = match form.as_deref() {
            Some("variance" | "sd" | "factor") => words
                .get(1)
                .map(|first| Range::new(first.start, row.key.end)),
            Some("effects") => row.value,
            _ => None,
        };
        for (id, range) in names.map(|r| self.names(r)).unwrap_or_default() {
            if self.names.random_effects.insert(id.clone()) {
                self.declare("random_effect", &id, range);
            }
        }
    }

    /// The states and algebraic variables a row of differential equations names.
    fn collect_states(&mut self, row: &Row) {
        let key = row.key.text(self.clean);
        if is_state_row(key) && row.value.is_none() {
            let (names, _) = self.state_row(row);
            for (id, range) in self.names(names) {
                self.declare("state", &id, range);
                self.names.states.insert(id);
            }
        } else if normal(key) == "algebraic" {
            let ids = self.ids_in(row, "id");
            self.names.states.extend(ids);
        } else if normal(key).starts_with("algebraic ") {
            let id = pieces(self.clean, row.key)[1].text(self.clean);
            self.names.states.extend(rows::name(id));
        }
    }

    /// The classes a mixture's row names, for the expressions that branch on them.
    fn collect_classes(&mut self, section: &Section<'d>, row: &Row) {
        let words = pieces(self.clean, row.key);
        let ids = match (normal(words[0].text(self.clean)).as_str(), words.get(1)) {
            ("class", Some(id)) => self.readable(*id),
            ("classes", None) => self.ids_in(row, "id"),
            _ => Vec::new(),
        };
        let mixture = section.id.clone().unwrap_or_default();
        let classes = self.names.mixtures.entry(mixture).or_default();
        for id in ids {
            if !classes.contains(&id) {
                classes.push(id);
            }
        }
    }

    /// The name in `range` where it can be read. The second pass reports one that cannot.
    fn readable(&self, range: Range) -> Vec<String> {
        let name: Result<String, TextError> = rows::name(range.text(self.clean));
        name.into_iter().collect()
    }

    /// Whether the document has declared `id` as a name of `class`.
    pub(super) fn is_declared(&self, class: &str, id: &str) -> bool {
        self.declared.iter().any(|d| d.class == class && d.id == id)
    }

    /// Every `field = NAME` in a row, for names a record declares.
    pub(super) fn ids_in(&self, row: &Row, field: &str) -> Vec<String> {
        let text = row.range.text(self.clean);
        text.match_indices(field)
            .filter(|(i, _)| !text[..*i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
            .filter_map(|(i, _)| {
                let rest = text[i + field.len()..]
                    .trim_start()
                    .strip_prefix('=')?
                    .trim_start();
                let end = rest
                    .find([',', '}', ')', ']', ' ', '\n'])
                    .unwrap_or(rest.len());
                rows::name(&rest[..end]).ok()
            })
            .collect()
    }

    /// `State A, B [mg]`: the names, and the unit they share.
    pub(super) fn state_row(&self, row: &Row) -> (Range, Option<Range>) {
        let words = pieces(self.clean, row.range);
        let start = words.get(1).map_or(row.range.end, |r| r.start);
        split_unit(self.clean, Range::new(start, row.range.end))
    }

    /// The covariate an input row reads, `CP = covariate(CP_OBS) [mg/L]`, with its range.
    pub(super) fn input_covariate(&self, row: &Row) -> Option<(String, Range)> {
        let (value, _) = split_unit(self.clean, row.value?);
        let text = value.text(self.clean);
        let open = text
            .find('(')
            .filter(|i| text[..*i].trim() == "covariate")?;
        let inside = text.strip_suffix(')')?;
        let range = trim(
            self.clean,
            Range::new(value.start + open + 1, value.start + inside.len()),
        );
        Some((rows::name(range.text(self.clean)).ok()?, range))
    }
}
