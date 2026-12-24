//! Themes, plotsets and figures in a project (issue #87, slice 4; `docs/plotting.md` section 6,
//! `docs/project-contract.md` section 19).
//!
//! A theme record (`thm:`) holds a whole `mantra.plot-theme/v1alpha1` under a name. A plotset
//! (`pls:`) is an ordered list of named plots, each a `mantra plot` builder and its arguments,
//! with the runs its arguments read declared as source rules (a pinned run or attempt, or a query
//! resolved when it is rendered: a ref, the latest attempt of an analysis), the documents its checks
//! read inline, a theme (a built-in or a theme record, pinned when the plotset is recorded) with
//! its patches, a page size and the formats it exports. A figure (`fig:`) is the manifest of one
//! rendering of one plot: the runs each rule resolved to, the specification and the resolved theme
//! as objects, the settings, the lifecycle state, the figure it supersedes, and the exported bytes.
//!
//! A figure's id covers everything in its manifest but the exports: the rendering prints the id
//! in its footer and carries it in its metadata, so the bytes cannot be part of what they name.
//! They are objects, verified by digest, and a figure is verified by drawing it again from its
//! specification, theme and settings and comparing the bytes. Nothing here draws anything.

use crate::comparison::{Comparison, Standing};
use crate::identity::{content_id, Digest, IdKind};
use crate::layout::*;
use crate::manifests::{Agent, RefKind};
use crate::store::{Store, StoreError};
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use mantra_plot_spec::theme::Theme;
use mantra_plot_spec::{short_figure_id, BuilderId, RenderFormat, PLOT_THEME_SCHEMA};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const THEME_RECORD_SCHEMA: &str = "mantra.theme-record/v1alpha1";
pub const PLOTSET_SCHEMA: &str = "mantra.plotset/v1alpha1";
pub const FIGURE_SCHEMA: &str = "mantra.figure/v1alpha1";
pub const FIGURE_LIST_SCHEMA: &str = "mantra.figure-list/v1alpha1";
/// The fewest hex characters a figure id prefix is resolved from.
pub const MINIMUM_FIGURE_PREFIX_HEX: usize = 6;

type Result<T> = std::result::Result<T, StoreError>;

fn invalid(message: impl Into<String>) -> StoreError {
    StoreError::Invalid(message.into())
}

// ---- themes ------------------------------------------------------------------------------------

/// What a theme record was made from, where it was made from a built-in and patches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThemeDerivation {
    /// A built-in theme's name.
    pub base: String,
    /// `sha256:<hex>` of each patch's canonical JSON, in the order applied.
    pub patch_digests: Vec<String>,
}

/// `manifests/themes/<id>.json`: a whole theme, which a plotset names as its base.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra theme record")]
pub struct ThemeRecord {
    /// Always `mantra.theme-record/v1alpha1`.
    pub schema_version: String,
    /// `thm:<64 hex>`, the content id of this manifest without this field.
    pub theme_id: String,
    /// The theme, resolved: every token, as `mantra plot theme` prints one.
    pub theme: Theme,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<ThemeDerivation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl ThemeRecord {
    pub fn computed_id(&self) -> std::result::Result<String, String> {
        content_id(IdKind::Theme, self)
    }

    pub fn with_id(mut self) -> std::result::Result<Self, String> {
        self.theme_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.schema_version != THEME_RECORD_SCHEMA {
            return Err(format!("theme record schema `{}`", self.schema_version));
        }
        IdKind::Theme.validate(&self.theme_id)?;
        if self.computed_id()? != self.theme_id {
            return Err(format!(
                "theme id {} is not its content's id",
                self.theme_id
            ));
        }
        if self.theme.schema_version != PLOT_THEME_SCHEMA {
            return Err(format!(
                "the theme's schema is `{}`, not {PLOT_THEME_SCHEMA}",
                self.theme.schema_version
            ));
        }
        let problems = self.theme.problems();
        if !problems.is_empty() {
            return Err(format!("the theme is invalid: {}", problems.join("; ")));
        }
        Ok(())
    }
}

// ---- plotsets ----------------------------------------------------------------------------------

/// Where a plot's run comes from. A pinned rule names one run for good; a query is resolved when
/// the plotset is rendered, and the figure records the run it gave.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SourceRule {
    /// A run, by id (`run-...`).
    Run {
        /// The run's id; it must be in the project when the plotset is recorded.
        run: String,
    },
    /// The run an attempt recorded, by attempt id.
    Attempt {
        /// The attempt's id; it must be in the project, with a run, when the plotset is recorded.
        attempt: String,
    },
    /// The run or attempt a ref names when the plotset is rendered.
    Ref {
        /// The ref's name, resolved when the plotset is rendered.
        name: String,
    },
    /// The attempt of an analysis that ended last with a run recorded, when the plotset is
    /// rendered (`an:` id or a ref name of one).
    Latest {
        /// The analysis, by `an:` id or a ref name of one.
        analysis: String,
    },
}

impl SourceRule {
    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Run { .. } | Self::Attempt { .. })
    }

    fn describe(&self) -> String {
        match self {
            Self::Run { run } => format!("run {run}"),
            Self::Attempt { attempt } => format!("attempt {attempt}"),
            Self::Ref { name } => format!("ref {name}"),
            Self::Latest { analysis } => format!("the latest attempt of {analysis}"),
        }
    }
}

/// Which file of a source's run an argument is: the bundle directory (which every builder reads),
/// or the model or events file it holds (what `mantra vpc` and `mantra nca-check` take first).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourcePart {
    #[default]
    Bundle,
    Model,
    Events,
}

impl SourcePart {
    fn word(self) -> &'static str {
        match self {
            Self::Bundle => "bundle",
            Self::Model => "model",
            Self::Events => "events",
        }
    }
}

/// An argument that a rendering replaces with a path: a source's run (`{"source": "fit"}`, with
/// `"part": "model"` for its model file), one of the plotset's documents written to a file
/// (`{"document": "vpc_request"}`), or the summary the plot's check wrote (`{"summary": true}`).
/// Exactly one of the three.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputArgument {
    /// A declared source by name: the path of its run's bundle, or of the file `part` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Which file of the source's run (`bundle`, `model`, `events`); only beside `source`, and
    /// absent is `bundle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<SourcePart>,
    /// One of the plotset's `documents` by name, written to a file whose path is the argument.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,
    /// `true`: the path of the summary the plot's single `check` wrote; only in the plot's own
    /// arguments, and only after a check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<bool>,
    /// The summary one of the plot's named `checks` wrote, by its name (issue #380).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_of: Option<String>,
    /// Written before the path as `LABEL=PATH`, for a flag that takes one (`plot ridgeline
    /// --source`); absent is the path alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl InputArgument {
    /// `text` as the command line has it: after the label and `=` where the input has one.
    pub fn labelled(&self, text: String) -> String {
        match &self.label {
            Some(label) => format!("{label}={text}"),
            None => text,
        }
    }
}

/// One argument of a plot's command line: literal text, or an input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PlotArgument {
    Text(String),
    Input(InputArgument),
}

impl PlotArgument {
    /// The argument as a figure records it: text as it is, an input by its placeholder
    /// (`<source:fit>`, `<source:fit/model>`, `<document:vpc_request>`, `<summary>`), so the record
    /// names no path of the machine that rendered it. A labelled input keeps its label
    /// (`LABEL=<source:fit>`).
    pub fn placeholder(&self) -> String {
        match self {
            Self::Input(input) => input.labelled(self.unlabelled()),
            Self::Text(text) => text.clone(),
        }
    }

    fn unlabelled(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Input(InputArgument {
                summary_of: Some(name),
                ..
            }) => format!("<summary:{name}>"),
            Self::Input(input) => match (&input.source, &input.document, input.summary) {
                (Some(source), _, _) => match input.part.unwrap_or_default() {
                    SourcePart::Bundle => format!("<source:{source}>"),
                    part => format!("<source:{source}/{}>", part.word()),
                },
                (None, Some(document), _) => format!("<document:{document}>"),
                _ => "<summary>".into(),
            },
        }
    }
}

/// The predictive checks a plot may run before it is drawn, writing the summary it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum CheckCommand {
    #[serde(rename = "vpc")]
    Vpc,
    #[serde(rename = "nca-check")]
    NcaCheck,
}

impl CheckCommand {
    pub fn word(self) -> &'static str {
        match self {
            Self::Vpc => "vpc",
            Self::NcaCheck => "nca-check",
        }
    }
}

/// A check a plot runs first: `mantra vpc` or `mantra nca-check` with these arguments, its
/// summary written where the plot's `{"summary": true}` argument reads it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckStep {
    /// The check's name among a plot's `checks` (issue #380): what a `summary_of` argument
    /// reads. A plot's single `check` has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub command: CheckCommand,
    /// The check's command line after its name: literal text and inputs (a source, a document).
    pub arguments: Vec<PlotArgument>,
}

/// A page: CSS pixels (96 per inch) and the PNG's pixels per inch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotSize {
    /// The page's width in CSS pixels; positive.
    pub width: f64,
    /// The page's height in CSS pixels; positive.
    pub height: f64,
    /// The PNG's pixels per inch; positive.
    pub dpi: f64,
}

impl Default for PlotSize {
    fn default() -> Self {
        Self {
            width: 720.0,
            height: 480.0,
            dpi: 192.0,
        }
    }
}

impl PlotSize {
    fn problems(&self, at: &str) -> Vec<String> {
        [
            ("width", self.width),
            ("height", self.height),
            ("dpi", self.dpi),
        ]
        .iter()
        .filter(|(_, v)| !(v.is_finite() && *v > 0.0))
        .map(|(name, v)| format!("{at}.{name}: {v} is not positive"))
        .collect()
    }
}

/// One plot of a plotset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotEntry {
    /// Unique in the plotset; letters, digits, `-`, `_` and `.`.
    pub name: String,
    /// The `mantra plot` builder: `observations`, `residuals`, `vpc`, `forest`, ...
    pub builder: String,
    /// A check run before the plot is drawn, whose summary an argument reads as
    /// `{"summary": true}`; absent runs none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<CheckStep>,
    /// Several checks run before the plot is drawn, each named (issue #380): the same check of
    /// two models, drawn side by side. A plot has a `check` or `checks`, not both.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<CheckStep>,
    /// The builder's command line after its name (no `--output`): literal text and inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<PlotArgument>,
    /// The plot's own base theme (issue #471), named as the plotset's `theme.base` is and pinned
    /// as it is; absent is the plotset's. The plotset's patches still apply to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theme_base: Option<String>,
    /// JSON merge patches applied after the plotset's own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub theme_patches: Vec<Value>,
    /// The plot's own page; absent is the plotset's `size`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<PlotSize>,
    /// The plot's own export formats, none twice; absent is the plotset's `formats`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formats: Option<Vec<RenderFormat>>,
}

/// A plot a plotset names and does not draw, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OmittedPlot {
    /// The plot's name, distinct from every plot's and every other omitted plot's.
    pub name: String,
    /// The `mantra plot` builder the plot would have run.
    pub builder: String,
    /// Why the inputs could not supply the plot; never empty.
    pub reason: String,
}

impl PlotEntry {
    /// Every check the plot runs, in order: its single `check`, or its named `checks`.
    pub fn all_checks(&self) -> Vec<&CheckStep> {
        self.check.iter().chain(self.checks.iter()).collect()
    }
}

/// The theme every plot starts from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotsetTheme {
    /// A built-in (`light`, `dark`, `print`) or a theme record (`thm:` id, or a ref name of one,
    /// pinned to its id when the plotset is recorded).
    pub base: String,
    /// JSON merge patches (RFC 7396) applied in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<Value>,
}

impl Default for PlotsetTheme {
    fn default() -> Self {
        Self {
            base: "light".into(),
            patches: Vec::new(),
        }
    }
}

fn default_formats() -> Vec<RenderFormat> {
    vec![RenderFormat::Svg, RenderFormat::Png]
}

/// `manifests/plotsets/<id>.json`, and the document a plotset is written as: the same schema,
/// the id, time and agent filled in when it is recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra plotset")]
pub struct Plotset {
    /// Always `mantra.plotset/v1alpha1`.
    pub schema_version: String,
    /// `pls:<64 hex>`, the content id without this field; absent in a document not yet recorded.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plotset_id: String,
    /// Figures of a plot supersede the earlier figures of the plot of that name in a plotset of
    /// this name.
    pub name: String,
    /// What the plotset is for, in words; absent is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub theme: PlotsetTheme,
    #[serde(default)]
    pub size: PlotSize,
    /// The formats each plot is exported in, at least one and none twice; absent is `svg` and
    /// `png`.
    #[serde(default = "default_formats")]
    pub formats: Vec<RenderFormat>,
    /// The runs the plots read, each a rule under a file-safe name that some plot's input reads.
    pub sources: BTreeMap<String, SourceRule>,
    /// Documents an argument writes to a file (a VPC request), by name, inline.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub documents: BTreeMap<String, Value>,
    /// The plots in order, at least one, each under a unique name.
    pub plots: Vec<PlotEntry>,
    /// The plots a starter could not write from the inputs it was given, each with the reason
    /// (issue #380): reported by validation and rendering, never drawn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<OmittedPlot>,
    /// Display aliases for ids the footer prints (the exact ids stay in the metadata).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    /// A directory under the project's root where a rendering also writes each export as
    /// `<plot>.<svg|png>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<String>,
    /// An earlier plotset this one replaces; it and its figures stay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    /// RFC 3339 UTC; absent in a document not yet recorded.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub recorded_at: String,
    /// Who recorded the plotset; absent in a document not yet recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<Agent>,
}

fn is_file_safe(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn argument_problems(
    arguments: &[PlotArgument],
    at: &str,
    plotset: &Plotset,
    summary_allowed: bool,
    named: &[&str],
    out: &mut Vec<String>,
) {
    for (index, argument) in arguments.iter().enumerate() {
        let PlotArgument::Input(input) = argument else {
            continue;
        };
        let at = format!("{at}.arguments[{index}]");
        let given = [
            input.source.is_some(),
            input.document.is_some(),
            input.summary.is_some(),
            input.summary_of.is_some(),
        ]
        .iter()
        .filter(|g| **g)
        .count();
        if given != 1 {
            out.push(format!(
                "{at}: an input names exactly one of source, document and summary"
            ));
            continue;
        }
        if let Some(name) = &input.summary_of {
            if !named.contains(&name.as_str()) {
                out.push(format!(
                    "{at}: no check `{name}` is declared among the plot's `checks`{}",
                    if summary_allowed {
                        " (its single `check` is read by `{\"summary\": true}`)"
                    } else {
                        ""
                    }
                ));
            }
        }
        if input.part.is_some() && input.source.is_none() {
            out.push(format!("{at}: `part` belongs to a source"));
        }
        if input
            .label
            .as_ref()
            .is_some_and(|label| label.is_empty() || label.contains('='))
        {
            out.push(format!("{at}: a label is not empty and holds no `=`"));
        }
        if let Some(source) = &input.source {
            if !plotset.sources.contains_key(source) {
                out.push(format!("{at}: no source `{source}` is declared"));
            }
        }
        if let Some(document) = &input.document {
            if !plotset.documents.contains_key(document) {
                out.push(format!("{at}: no document `{document}` is declared"));
            }
        }
        if let Some(summary) = input.summary {
            if !summary {
                out.push(format!("{at}: `summary` is `true` or absent"));
            } else if !summary_allowed {
                out.push(format!(
                    "{at}: a summary is what the plot's check writes; only the plot's own arguments read it, after a check"
                ));
            }
        }
    }
}

impl Plotset {
    pub fn computed_id(&self) -> std::result::Result<String, String> {
        content_id(IdKind::Plotset, self)
    }

    pub fn with_id(mut self) -> std::result::Result<Self, String> {
        self.plotset_id = self.computed_id()?;
        Ok(self)
    }

    /// What is wrong with the document itself, each problem naming its field. Whether a plot's
    /// builder and arguments are a `mantra plot` command line is the CLI's to say.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != PLOTSET_SCHEMA {
            out.push(format!(
                "schema_version: `{}` is not {PLOTSET_SCHEMA}",
                self.schema_version
            ));
        }
        if !is_file_safe(&self.name) {
            out.push(format!(
                "name: `{}` is not letters, digits, `-`, `_` and `.`",
                self.name
            ));
        }
        if self.plots.is_empty() {
            out.push("plots: a plotset holds at least one plot".into());
        }
        out.extend(self.size.problems("size"));
        let mut check_formats = |formats: &[RenderFormat], at: &str| {
            if formats.is_empty() {
                out.push(format!("{at}: at least one format"));
            }
            let distinct: BTreeSet<_> = formats.iter().map(|f| format!("{f:?}")).collect();
            if distinct.len() != formats.len() {
                out.push(format!("{at}: a format is listed twice"));
            }
        };
        check_formats(&self.formats, "formats");
        for (index, plot) in self.plots.iter().enumerate() {
            if let Some(formats) = &plot.formats {
                check_formats(formats, &format!("plots[{index}].formats"));
            }
        }
        for patch in &self.theme.patches {
            if !patch.is_object() {
                out.push("theme.patches: a merge patch is a JSON object".into());
            }
        }
        if self.theme.base.trim().is_empty() {
            out.push("theme.base: a built-in theme or a theme record".into());
        }
        for name in self.sources.keys() {
            if !is_file_safe(name) {
                out.push(format!(
                    "sources: `{name}` is not letters, digits, `-`, `_` and `.`"
                ));
            }
        }
        for name in self.documents.keys() {
            if !is_file_safe(name) {
                out.push(format!(
                    "documents: `{name}` is not letters, digits, `-`, `_` and `.`"
                ));
            }
        }
        for (name, rule) in &self.sources {
            let empty = match rule {
                SourceRule::Run { run } => run.trim().is_empty(),
                SourceRule::Attempt { attempt } => attempt.trim().is_empty(),
                SourceRule::Ref { name } => name.trim().is_empty(),
                SourceRule::Latest { analysis } => analysis.trim().is_empty(),
            };
            if empty {
                out.push(format!("sources.{name}: the rule names nothing"));
            }
        }
        let mut names = BTreeSet::new();
        let mut read_sources = BTreeSet::new();
        let mut read_documents = BTreeSet::new();
        for (index, plot) in self.plots.iter().enumerate() {
            let at = format!("plots[{index}]");
            if !is_file_safe(&plot.name) {
                out.push(format!(
                    "{at}.name: `{}` is not letters, digits, `-`, `_` and `.`",
                    plot.name
                ));
            } else if !names.insert(plot.name.as_str()) {
                out.push(format!("{at}.name: `{}` is listed twice", plot.name));
            }
            if plot.builder.trim().is_empty() {
                out.push(format!("{at}.builder: a `mantra plot` builder"));
            }
            if let Some(size) = &plot.size {
                out.extend(size.problems(&format!("{at}.size")));
            }
            if plot
                .theme_base
                .as_deref()
                .is_some_and(|b| b.trim().is_empty())
            {
                out.push(format!(
                    "{at}.theme_base: a built-in theme or a theme record"
                ));
            }
            for patch in &plot.theme_patches {
                if !patch.is_object() {
                    out.push(format!(
                        "{at}.theme_patches: a merge patch is a JSON object"
                    ));
                }
            }
            if let Some(check) = &plot.check {
                argument_problems(
                    &check.arguments,
                    &format!("{at}.check"),
                    self,
                    false,
                    &[],
                    &mut out,
                );
                if check.name.is_some() {
                    out.push(format!("{at}.check: a single check takes no name"));
                }
                if !plot.checks.is_empty() {
                    out.push(format!("{at}: a plot has a `check` or `checks`, not both"));
                }
            }
            let mut named: Vec<&str> = Vec::new();
            for (index, check) in plot.checks.iter().enumerate() {
                let at = format!("{at}.checks[{index}]");
                argument_problems(&check.arguments, &at, self, false, &[], &mut out);
                match check.name.as_deref() {
                    Some(name) if is_file_safe(name) && !named.contains(&name) => named.push(name),
                    Some(name) if named.contains(&name) => {
                        out.push(format!("{at}: a second check named `{name}`"));
                    }
                    Some(name) => out.push(format!(
                        "{at}: `{name}` is not a name (letters, digits, `-`, `_` and `.`)"
                    )),
                    None => out.push(format!("{at}: a check among `checks` has a name")),
                }
            }
            argument_problems(
                &plot.arguments,
                &at,
                self,
                plot.check.is_some(),
                &named,
                &mut out,
            );
            for name in &named {
                let read = plot.arguments.iter().any(|a| {
                    matches!(a, PlotArgument::Input(i) if i.summary_of.as_deref() == Some(name))
                });
                if !read {
                    out.push(format!(
                        "{at}: the check `{name}`'s summary is read by no argument (`{{\"summary_of\": \"{name}\"}}`)"
                    ));
                }
            }
            let all = plot
                .all_checks()
                .into_iter()
                .flat_map(|c| c.arguments.iter())
                .chain(plot.arguments.iter());
            let mut reads_summary = false;
            for argument in all {
                if let PlotArgument::Input(input) = argument {
                    if let Some(source) = &input.source {
                        read_sources.insert(source.clone());
                    }
                    if let Some(document) = &input.document {
                        read_documents.insert(document.clone());
                    }
                    reads_summary |= input.summary == Some(true);
                }
            }
            if plot.check.is_some() && !reads_summary {
                out.push(format!(
                    "{at}: the check's summary is read by no argument (`{{\"summary\": true}}`)"
                ));
            }
        }
        for (index, omitted) in self.omitted.iter().enumerate() {
            let at = format!("omitted[{index}] ({})", omitted.name);
            if !is_file_safe(&omitted.name) {
                out.push(format!(
                    "{at}.name: `{}` is not letters, digits, `-`, `_` and `.`",
                    omitted.name
                ));
            }
            if omitted.reason.trim().is_empty() {
                out.push(format!("{at}: an omitted plot states its reason"));
            }
            if self.plots.iter().any(|p| p.name == omitted.name)
                || self.omitted[..index].iter().any(|o| o.name == omitted.name)
            {
                out.push(format!("{at}: `{}` is named twice", omitted.name));
            }
        }
        for name in self.sources.keys() {
            if !read_sources.contains(name) {
                out.push(format!("sources.{name}: no plot reads it"));
            }
        }
        for name in self.documents.keys() {
            if !read_documents.contains(name) {
                out.push(format!("documents.{name}: no plot reads it"));
            }
        }
        for (id, alias) in &self.aliases {
            if id.trim().is_empty() || alias.trim().is_empty() {
                out.push("aliases: an alias maps an id to a display text, neither empty".into());
            }
        }
        if let Some(destination) = &self.destination {
            let path = std::path::Path::new(destination);
            if destination.trim().is_empty()
                || path.is_absolute()
                || path
                    .components()
                    .any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
                out.push(format!(
                    "destination: `{destination}` is not a relative path inside the project"
                ));
            }
        }
        out
    }

    /// A recorded plotset: its id, time and agent, a pinned theme, and a sound document.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let problems = self.problems();
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }
        IdKind::Plotset.validate(&self.plotset_id)?;
        if self.computed_id()? != self.plotset_id {
            return Err(format!(
                "plotset id {} is not its content's id",
                self.plotset_id
            ));
        }
        if self.recorded_at.is_empty() || self.agent.is_none() {
            return Err("a recorded plotset has its time and agent".into());
        }
        for (at, base) in self.theme_bases() {
            if Theme::built_in(base).is_none() {
                IdKind::Theme.validate(base).map_err(|_| {
                    format!(
                        "{at} `{base}` is neither a built-in ({}) nor a theme record's id",
                        Theme::BUILT_IN.join(", ")
                    )
                })?;
            }
        }
        if let Some(earlier) = &self.supersedes {
            IdKind::Plotset.validate(earlier)?;
            if earlier == &self.plotset_id {
                return Err("a plotset cannot supersede itself".into());
            }
        }
        Ok(())
    }

    /// Every base theme the plotset names with where it names it: its own, then each plot's.
    pub fn theme_bases(&self) -> Vec<(String, &str)> {
        let plots = self.plots.iter().enumerate().filter_map(|(i, plot)| {
            let base = plot.theme_base.as_deref()?;
            Some((format!("plots[{i}].theme_base"), base))
        });
        std::iter::once(("theme.base".to_string(), self.theme.base.as_str()))
            .chain(plots)
            .collect()
    }

    /// The base theme `plot` is drawn under: its own, else the plotset's.
    pub fn theme_base_of<'a>(&'a self, plot: &'a PlotEntry) -> &'a str {
        plot.theme_base.as_deref().unwrap_or(&self.theme.base)
    }

    /// The plot of this name.
    pub fn plot(&self, name: &str) -> Option<&PlotEntry> {
        self.plots.iter().find(|p| p.name == name)
    }
}

/// Records a plotset document: the theme base pinned to a theme record's id where it names one by
/// ref, pinned sources and the superseded plotset checked to be here, the id, time and agent
/// filled in. The plotset is returned unrecorded; `Store::record_plotset` writes it.
pub fn prepare_plotset(
    store: &Store,
    mut plotset: Plotset,
    supersedes: Option<String>,
    recorder: &crate::Recorder,
) -> Result<Plotset> {
    let problems = plotset.problems();
    if !problems.is_empty() {
        return Err(invalid(format!(
            "the plotset is invalid: {}",
            problems.join("; ")
        )));
    }
    let pinned = |at: &str, base: &str| -> Result<String> {
        if Theme::built_in(base).is_some() {
            return Ok(base.to_string());
        }
        let neither = || {
            invalid(format!(
                "{at} `{base}` is neither a built-in ({}) nor a theme record of the project",
                Theme::BUILT_IN.join(", ")
            ))
        };
        let id = store.resolve(base).map_err(|_| neither())?;
        store.theme(&id).map_err(|_| neither())?;
        Ok(id)
    };
    plotset.theme.base = pinned("theme.base", &plotset.theme.base)?;
    for (i, plot) in plotset.plots.iter_mut().enumerate() {
        if let Some(base) = &plot.theme_base {
            plot.theme_base = Some(pinned(&format!("plots[{i}].theme_base"), base)?);
        }
    }
    for (name, rule) in &plotset.sources {
        match rule {
            SourceRule::Run { run } => {
                store.run(run).map_err(|_| {
                    invalid(format!("sources.{name}: run {run} is not in the project"))
                })?;
            }
            SourceRule::Attempt { attempt } => {
                let record = store.attempt(attempt).map_err(|_| {
                    invalid(format!(
                        "sources.{name}: attempt {attempt} is not in the project"
                    ))
                })?;
                if record.run_id.is_none() {
                    return Err(invalid(format!(
                        "sources.{name}: attempt {attempt} recorded no run"
                    )));
                }
            }
            SourceRule::Ref { .. } | SourceRule::Latest { .. } => {}
        }
    }
    if let Some(earlier) = &supersedes {
        let earlier = store.resolve(earlier)?;
        store.plotset(&earlier)?;
        plotset.supersedes = Some(earlier);
    }
    plotset.plotset_id = String::new();
    plotset.recorded_at = recorder.recorded_at.clone();
    plotset.agent = Some(recorder.agent.clone());
    let plotset = plotset.with_id().map_err(StoreError::Invalid)?;
    plotset.validate().map_err(StoreError::Invalid)?;
    Ok(plotset)
}

// ---- figures -----------------------------------------------------------------------------------

/// Where a figure stands: a draft, reviewed, or final. A figure moves forward only, and each
/// move is a new figure superseding the one before (its watermark and footer change).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Lifecycle {
    Draft,
    Reviewed,
    Final,
}

impl Lifecycle {
    pub fn word(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Reviewed => "reviewed",
            Self::Final => "final",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "draft" => Some(Self::Draft),
            "reviewed" => Some(Self::Reviewed),
            "final" => Some(Self::Final),
            _ => None,
        }
    }
}

/// A source rule as a rendering resolved it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedSource {
    pub name: String,
    pub rule: SourceRule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    pub run_id: String,
    /// The command that wrote the run (`fit`, `simulate`, ...).
    pub command: String,
    /// The run's own status.
    pub status: RunBundleStatus,
}

/// The plotset and plot a figure was drawn for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigurePlot {
    pub plotset_id: String,
    pub plotset_name: String,
    pub plot: String,
    /// The sources the rendering bound to another run than the plotset's rule gives
    /// (`render-plotset --bind`, issue #466), each by the rule it was bound with; only those this
    /// plot reads. A plot has one line of figures per set of bindings.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bindings: BTreeMap<String, SourceRule>,
}

/// The theme a figure was drawn under, resolved through its patches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigureTheme {
    /// The resolved theme's name.
    pub name: String,
    /// A built-in's name or a theme record's id.
    pub base: String,
    /// The plotset's, the plot's and the rendering's patches, in the order applied.
    pub patch_digests: Vec<String>,
    /// `sha256:<hex>` of the resolved theme's canonical JSON.
    pub digest: String,
    /// The resolved theme's JSON, an object.
    pub object: Digest,
}

/// The check a plot ran before it was drawn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigureCheck {
    /// Its name among the plot's `checks`; absent for a single `check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub command: String,
    /// Inputs as placeholders, as [`FigureManifest::arguments`].
    pub arguments: Vec<String>,
    /// The summary it wrote, an object.
    pub summary: Digest,
}

/// How the figure was drawn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigureRender {
    /// CSS pixels.
    pub width: f64,
    pub height: f64,
    /// Pixels per inch of the PNG.
    pub dpi: f64,
    pub font: String,
    pub renderer: BuilderId,
    /// The software line the footer prints.
    pub software: String,
}

/// One rendering's bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigureExport {
    pub format: RenderFormat,
    /// The bytes, an object.
    pub digest: Digest,
}

/// How a recorded comparison stands each attempt a figure reads, where it reads two or more.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonStanding {
    pub comparison: String,
    pub attempt_id: String,
    /// `reference`, `compared`, `failed` or `indeterminate`.
    pub standing: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `manifests/figures/<id>.json`: one rendering of one plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra figure")]
pub struct FigureManifest {
    /// Always `mantra.figure/v1alpha1`.
    pub schema_version: String,
    /// `fig:<64 hex>`: the content id of this manifest without this field and without
    /// `exports`, which print it.
    pub figure_id: String,
    pub title: String,
    /// The `mantra plot` builder.
    pub builder: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plotset: Option<FigurePlot>,
    pub sources: Vec<ResolvedSource>,
    /// The builder's arguments, inputs as placeholders (`<source:fit>`, `<document:request>`,
    /// `<summary>`).
    pub arguments: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<FigureCheck>,
    /// The named checks the plot ran (issue #380), in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<FigureCheck>,
    /// The documents the arguments wrote to files, by name, each an object.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub documents: BTreeMap<String, Digest>,
    /// The `mantra.plot-spec` figure, an object.
    pub spec: Digest,
    /// The figure's own digest (`Figure::digest`): what it shows, apart from any rendering.
    pub figure_digest: String,
    pub theme: FigureTheme,
    pub render: FigureRender,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    pub lifecycle: Lifecycle,
    /// Why it moved to its lifecycle state, in the words of whoever moved it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The figure this one replaces: an earlier rendering of the plot, or the same figure in an
    /// earlier lifecycle state. It stays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparisons: Vec<ComparisonStanding>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
    /// The bytes of each format, objects; not covered by the id.
    pub exports: Vec<FigureExport>,
}

impl FigureManifest {
    pub fn computed_id(&self) -> std::result::Result<String, String> {
        let mut value = serde_json::to_value(self).map_err(|e| e.to_string())?;
        value
            .as_object_mut()
            .ok_or_else(|| "a manifest is a JSON object".to_string())?
            .remove("exports");
        content_id(IdKind::Figure, &value)
    }

    pub fn with_id(mut self) -> std::result::Result<Self, String> {
        self.figure_id = self.computed_id()?;
        Ok(self)
    }

    /// The id as a footer prints it: `fig:` and twelve hex characters.
    pub fn short_id(&self) -> String {
        short_figure_id(&self.figure_id)
    }

    /// Every object the manifest names.
    pub fn payloads(&self) -> Vec<&Digest> {
        let mut out = vec![&self.spec, &self.theme.object];
        out.extend(
            self.check
                .iter()
                .chain(self.checks.iter())
                .map(|c| &c.summary),
        );
        out.extend(self.documents.values());
        out.extend(self.exports.iter().map(|e| &e.digest));
        out
    }

    pub fn export(&self, format: RenderFormat) -> Option<&FigureExport> {
        self.exports.iter().find(|e| e.format == format)
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.schema_version != FIGURE_SCHEMA {
            return Err(format!("figure schema `{}`", self.schema_version));
        }
        IdKind::Figure.validate(&self.figure_id)?;
        if self.computed_id()? != self.figure_id {
            return Err(format!(
                "figure id {} is not its content's id",
                self.figure_id
            ));
        }
        if self.title.trim().is_empty() || self.builder.trim().is_empty() {
            return Err("a figure names its title and builder".into());
        }
        if self.exports.is_empty() {
            return Err("a figure has at least one export".into());
        }
        let formats: BTreeSet<String> = self
            .exports
            .iter()
            .map(|e| format!("{:?}", e.format))
            .collect();
        if formats.len() != self.exports.len() {
            return Err("a format is exported twice".into());
        }
        for digest in self.payloads() {
            digest.validate()?;
        }
        let mut names = BTreeSet::new();
        for source in &self.sources {
            if !names.insert(source.name.as_str()) {
                return Err(format!("source `{}` is listed twice", source.name));
            }
            if !source.run_id.starts_with("run-") {
                return Err(format!("source `{}` names no run", source.name));
            }
        }
        for (name, value) in [
            ("width", self.render.width),
            ("height", self.render.height),
            ("dpi", self.render.dpi),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("render.{name} {value} is not positive"));
            }
        }
        if let Some(earlier) = &self.supersedes {
            IdKind::Figure.validate(earlier)?;
            if earlier == &self.figure_id {
                return Err("a figure cannot supersede itself".into());
            }
        }
        if let Some(plot) = &self.plotset {
            IdKind::Plotset.validate(&plot.plotset_id)?;
        }
        Ok(())
    }
}

/// Every figure of the project, in id order.
pub fn all_figures(store: &Store) -> Result<Vec<FigureManifest>> {
    store
        .list_ids(FIGURES_DIR)?
        .iter()
        .map(|id| store.figure(id))
        .collect()
}

/// The figures that supersede each figure.
pub fn superseded_by(figures: &[FigureManifest]) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for figure in figures {
        if let Some(earlier) = &figure.supersedes {
            out.entry(earlier.clone())
                .or_default()
                .push(figure.figure_id.clone());
        }
    }
    out
}

/// The current figure of a plot under `bindings`: the most recently recorded figure of a plot of
/// that name, in a plotset of that name, drawn under the same source bindings (none: the
/// plotset's own sources), that no figure supersedes.
pub fn current_figure(
    store: &Store,
    plotset_name: &str,
    plot: &str,
    bindings: &BTreeMap<String, SourceRule>,
) -> Result<Option<FigureManifest>> {
    let figures = all_figures(store)?;
    let later = superseded_by(&figures);
    Ok(figures
        .into_iter()
        .filter(|f| {
            f.plotset.as_ref().is_some_and(|p| {
                p.plotset_name == plotset_name && p.plot == plot && p.bindings == *bindings
            }) && !later.contains_key(&f.figure_id)
        })
        .max_by(|a, b| {
            (a.recorded_at.as_str(), a.figure_id.as_str())
                .cmp(&(b.recorded_at.as_str(), b.figure_id.as_str()))
        }))
}

/// The figure a text names: a ref name of a figure, a whole id, or a prefix of at least six hex
/// characters with or without `fig:` (the short id a footer prints). An ambiguous prefix is
/// refused, naming the figures it matches.
pub fn resolve_figure(store: &Store, text: &str) -> Result<String> {
    if let Some(target) = store.refs()?.refs.get(text) {
        if target.kind == RefKind::Figure {
            return Ok(target.id.clone());
        }
        return Err(invalid(format!("ref {text} names no figure")));
    }
    let hex = text.strip_prefix("fig:").unwrap_or(text);
    if hex.len() < MINIMUM_FIGURE_PREFIX_HEX
        || !hex
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(invalid(format!(
            "`{text}` is neither a figure ref nor a figure id or prefix of at least {MINIMUM_FIGURE_PREFIX_HEX} lowercase hex characters"
        )));
    }
    let matches: Vec<String> = store
        .list_ids(FIGURES_DIR)?
        .into_iter()
        .filter(|id| id.strip_prefix("fig:").is_some_and(|h| h.starts_with(hex)))
        .collect();
    match matches.len() {
        0 => Err(StoreError::NotFound {
            kind: "figure",
            id: text.to_string(),
        }),
        1 => Ok(matches.into_iter().next().unwrap()),
        _ => Err(invalid(format!(
            "`{text}` matches {} figures: {}",
            matches.len(),
            matches.join(", ")
        ))),
    }
}

/// The figure whose export has these bytes, with the format.
pub fn figure_of_bytes(
    store: &Store,
    bytes: &[u8],
) -> Result<Option<(FigureManifest, RenderFormat)>> {
    let digest = Digest::of_bytes(bytes);
    for figure in all_figures(store)? {
        if let Some(export) = figure.exports.iter().find(|e| e.digest == digest) {
            let format = export.format;
            return Ok(Some((figure, format)));
        }
    }
    Ok(None)
}

/// The rule a binding's text means (`--bind SOURCE=RUN|ATTEMPT|REF`): a run by its `run-` id, a
/// ref by its name, an attempt otherwise. A ref stays a ref, so a later rendering under the same
/// binding follows it; anything the project does not hold is refused by name.
pub fn binding_rule(store: &Store, source: &str, text: &str) -> Result<SourceRule> {
    let rule = if text.starts_with("run-") {
        SourceRule::Run { run: text.into() }
    } else if store.refs()?.refs.contains_key(text) {
        SourceRule::Ref { name: text.into() }
    } else {
        SourceRule::Attempt {
            attempt: text.into(),
        }
    };
    resolve_source(store, source, &rule)?;
    Ok(rule)
}

/// Resolves a source rule to the run it reads now: a pinned run or attempt as it is, a ref to
/// whatever run or attempt it names, the latest ended attempt of an analysis that recorded a run.
/// A run whose outputs are not all present (collected, withheld, missing) is refused by name.
pub fn resolve_source(store: &Store, name: &str, rule: &SourceRule) -> Result<ResolvedSource> {
    let from_attempt = |attempt: &str| -> Result<(Option<String>, String)> {
        let record = store.attempt(attempt).map_err(|_| {
            invalid(format!(
                "source {name}: attempt {attempt} is not in the project"
            ))
        })?;
        let run = record
            .run_id
            .ok_or_else(|| invalid(format!("source {name}: attempt {attempt} recorded no run")))?;
        Ok((Some(attempt.to_string()), run))
    };
    let (attempt_id, run_id) = match rule {
        SourceRule::Run { run } => (None, run.clone()),
        SourceRule::Attempt { attempt } => from_attempt(attempt)?,
        SourceRule::Ref { name: reference } => {
            let target = store.refs()?.refs.get(reference).cloned().ok_or_else(|| {
                invalid(format!("source {name}: no ref {reference} in the project"))
            })?;
            match target.kind {
                RefKind::Run => (None, target.id),
                RefKind::Attempt => from_attempt(&target.id)?,
                other => {
                    return Err(invalid(format!(
                        "source {name}: ref {reference} names a {other:?}, not a run or attempt"
                    )))
                }
            }
        }
        SourceRule::Latest { analysis } => {
            let analysis = store.resolve(analysis)?;
            store.analysis(&analysis).map_err(|_| {
                invalid(format!(
                    "source {name}: analysis {analysis} is not in the project"
                ))
            })?;
            let mut ended = Vec::new();
            for id in store.list_ids(ATTEMPTS_DIR)? {
                let attempt = store.attempt(&id)?;
                if attempt.analysis_id != analysis || attempt.run_id.is_none() {
                    continue;
                }
                if !matches!(
                    attempt.execution.state,
                    JobState::Completed | JobState::Partial
                ) {
                    continue;
                }
                ended.push((
                    attempt.execution.ended_at.clone().unwrap_or_default(),
                    id,
                    attempt.run_id.clone().unwrap(),
                ));
            }
            let (_, attempt, run) = ended.into_iter().max().ok_or_else(|| {
                invalid(format!(
                    "source {name}: analysis {analysis} has no ended attempt with a run"
                ))
            })?;
            (Some(attempt), run)
        }
    };
    let run = store.run(&run_id).map_err(|_| {
        invalid(format!(
            "source {name} ({}): run {run_id} is not in the project",
            rule.describe()
        ))
    })?;
    for digest in run.digests() {
        let state = store.payload_state(digest);
        if !matches!(state, crate::store::PayloadState::Present) {
            return Err(invalid(format!(
                "source {name}: run {run_id}'s payload {digest} is {}",
                state.word()
            )));
        }
    }
    Ok(ResolvedSource {
        name: name.to_string(),
        rule: rule.clone(),
        attempt_id: attempt_id.or_else(|| Some(run.attempt_id.clone())),
        run_id,
        command: run.command.clone(),
        status: run.status,
    })
}

/// How each recorded comparison that holds every one of `attempts` stands them, where a figure
/// reads two or more attempts (a forest over fits): the figure says whether the project compared
/// them and with what standing, never only that it drew them side by side.
pub fn comparison_standings(store: &Store, attempts: &[String]) -> Result<Vec<ComparisonStanding>> {
    let attempts: BTreeSet<&String> = attempts.iter().collect();
    if attempts.len() < 2 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for id in store.list_ids(COMPARISONS_DIR)? {
        let comparison: Comparison = store.comparison(&id)?;
        let holds = |attempt: &String| {
            comparison.reference == *attempt
                || comparison
                    .candidates
                    .iter()
                    .any(|c| c.attempt_id == *attempt)
        };
        if !attempts.iter().all(|a| holds(a)) {
            continue;
        }
        for attempt in &attempts {
            let (standing, reason) = if comparison.reference == **attempt {
                ("reference".to_string(), None)
            } else {
                let candidate = comparison
                    .candidates
                    .iter()
                    .find(|c| c.attempt_id == **attempt)
                    .expect("held");
                let reason = match &candidate.standing {
                    Standing::Failed { reason } | Standing::Indeterminate { reason } => {
                        Some(reason.clone())
                    }
                    Standing::Compared => None,
                };
                (candidate.standing.word().to_string(), reason)
            };
            out.push(ComparisonStanding {
                comparison: id.clone(),
                attempt_id: (*attempt).clone(),
                standing,
                reason,
            });
        }
    }
    Ok(out)
}

/// One row of `mantra project figures`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FigureRow {
    pub figure_id: String,
    pub short_id: String,
    pub title: String,
    pub builder: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plotset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot: Option<String>,
    /// The sources the figure's rendering bound to other runs (`render-plotset --bind`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bindings: BTreeMap<String, SourceRule>,
    pub lifecycle: Lifecycle,
    pub recorded_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded_by: Vec<String>,
    pub formats: Vec<RenderFormat>,
}

/// `mantra project figures`: the current figures (or every one), by plotset, plot and time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra figure list")]
pub struct FigureList {
    /// Always `mantra.figure-list/v1alpha1`.
    pub schema_version: String,
    /// Whether superseded figures are listed too.
    pub all: bool,
    pub figures: Vec<FigureRow>,
    /// Figures in each lifecycle state, of those listed.
    pub counts: BTreeMap<String, u64>,
    pub superseded: u64,
}

pub fn figure_list(store: &Store, all: bool) -> Result<FigureList> {
    let figures = all_figures(store)?;
    let later = superseded_by(&figures);
    let superseded = figures
        .iter()
        .filter(|f| later.contains_key(&f.figure_id))
        .count() as u64;
    let mut rows: Vec<FigureRow> = figures
        .iter()
        .filter(|f| all || !later.contains_key(&f.figure_id))
        .map(|f| FigureRow {
            figure_id: f.figure_id.clone(),
            short_id: f.short_id(),
            title: f.title.clone(),
            builder: f.builder.clone(),
            plotset: f.plotset.as_ref().map(|p| p.plotset_name.clone()),
            plot: f.plotset.as_ref().map(|p| p.plot.clone()),
            bindings: f
                .plotset
                .as_ref()
                .map(|p| p.bindings.clone())
                .unwrap_or_default(),
            lifecycle: f.lifecycle,
            recorded_at: f.recorded_at.clone(),
            supersedes: f.supersedes.clone(),
            superseded_by: later.get(&f.figure_id).cloned().unwrap_or_default(),
            formats: f.exports.iter().map(|e| e.format).collect(),
        })
        .collect();
    rows.sort_by(|a, b| {
        (&a.plotset, &a.plot, &a.recorded_at, &a.figure_id).cmp(&(
            &b.plotset,
            &b.plot,
            &b.recorded_at,
            &b.figure_id,
        ))
    });
    let mut counts = BTreeMap::new();
    for row in &rows {
        *counts.entry(row.lifecycle.word().to_string()).or_default() += 1;
    }
    Ok(FigureList {
        schema_version: FIGURE_LIST_SCHEMA.into(),
        all,
        figures: rows,
        counts,
        superseded,
    })
}

/// Whether a figure in `from` may move to `to`: forward only.
pub fn transition_allowed(from: Lifecycle, to: Lifecycle) -> std::result::Result<(), String> {
    if to > from {
        Ok(())
    } else {
        Err(format!(
            "a {} figure does not move to {}: a figure moves forward only (draft, reviewed, final); render the plot again for a new draft",
            from.word(),
            to.word()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent() -> Agent {
        Agent {
            frontend: "mantra".into(),
            user: None,
        }
    }

    fn document() -> Plotset {
        serde_json::from_value(serde_json::json!({
            "schema_version": PLOTSET_SCHEMA,
            "name": "diagnostics",
            "sources": {"fit": {"kind": "attempt", "attempt": "fit-20261103-120000-0001"}},
            "documents": {"request": {"schema_version": "mantra.vpc-request/v1alpha1"}},
            "plots": [
                {"name": "observations", "builder": "observations",
                 "arguments": [{"source": "fit"}, "--diagnostics", {"source": "fit"}]},
                {"name": "vpc", "builder": "vpc",
                 "check": {"command": "vpc", "arguments": [
                     {"source": "fit", "part": "model"}, {"source": "fit", "part": "events"},
                     "--request", {"document": "request"}]},
                 "arguments": [{"summary": true}]}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn a_plotset_document_reads_with_its_defaults_and_names_its_inputs_as_placeholders() {
        let plotset = document();
        assert!(plotset.problems().is_empty(), "{:?}", plotset.problems());
        assert_eq!(plotset.theme.base, "light");
        assert_eq!(plotset.formats, vec![RenderFormat::Svg, RenderFormat::Png]);
        let check = plotset.plots[1].check.as_ref().unwrap();
        let placeholders: Vec<String> = check.arguments.iter().map(|a| a.placeholder()).collect();
        assert_eq!(
            placeholders,
            [
                "<source:fit/model>",
                "<source:fit/events>",
                "--request",
                "<document:request>"
            ]
        );
        assert_eq!(plotset.plots[1].arguments[0].placeholder(), "<summary>");
    }

    #[test]
    fn a_plotset_document_names_each_problem() {
        let mut plotset = document();
        plotset.plots[0]
            .arguments
            .push(PlotArgument::Input(InputArgument {
                source: Some("missing".into()),
                part: None,
                document: Some("request".into()),
                ..Default::default()
            }));
        plotset.plots[0]
            .arguments
            .push(PlotArgument::Input(InputArgument {
                source: None,
                part: None,
                summary: Some(true),
                ..Default::default()
            }));
        plotset.plots[1].name = "observations".into();
        plotset.destination = Some("../outside".into());
        plotset.sources.insert(
            "unused".into(),
            SourceRule::Run {
                run: "run-x".into(),
            },
        );
        let problems = plotset.problems().join("\n");
        for expected in [
            "plots[0].arguments[3]: an input names exactly one of source, document and summary",
            "plots[0].arguments[4]: a summary is what the plot's check writes",
            "plots[1].name: `observations` is listed twice",
            "destination: `../outside` is not a relative path inside the project",
            "sources.unused: no plot reads it",
        ] {
            assert!(problems.contains(expected), "{expected}\n{problems}");
        }
    }

    #[test]
    fn a_figure_id_covers_everything_but_the_exports_and_a_lifecycle_moves_forward_only() {
        let digest = Digest::of_bytes(b"x");
        let figure = FigureManifest {
            schema_version: FIGURE_SCHEMA.into(),
            figure_id: String::new(),
            title: "Observations".into(),
            builder: "observations".into(),
            plotset: None,
            sources: vec![],
            arguments: vec!["<source:fit>".into()],
            check: None,
            checks: Vec::new(),
            documents: BTreeMap::new(),
            spec: digest.clone(),
            figure_digest: "sha256:00".into(),
            theme: FigureTheme {
                name: "light".into(),
                base: "light".into(),
                patch_digests: vec![],
                digest: "sha256:00".into(),
                object: digest.clone(),
            },
            render: FigureRender {
                width: 720.0,
                height: 480.0,
                dpi: 192.0,
                font: "DejaVu Sans".into(),
                renderer: BuilderId {
                    name: "mantra-plot-render".into(),
                    version: "0".into(),
                },
                software: "mantra 0".into(),
            },
            aliases: BTreeMap::new(),
            lifecycle: Lifecycle::Draft,
            note: None,
            supersedes: None,
            comparisons: vec![],
            recorded_at: "2026-11-03T00:00:00Z".into(),
            agent: agent(),
            exports: vec![],
        }
        .with_id()
        .unwrap();
        let mut exported = figure.clone();
        exported.exports.push(FigureExport {
            format: RenderFormat::Svg,
            digest: Digest::of_bytes(b"<svg/>"),
        });
        assert_eq!(exported.computed_id().unwrap(), figure.figure_id);
        exported.validate().unwrap();
        let mut moved = exported.clone();
        moved.lifecycle = Lifecycle::Final;
        assert_ne!(moved.computed_id().unwrap(), figure.figure_id);
        assert!(moved.validate().is_err());
        assert!(transition_allowed(Lifecycle::Draft, Lifecycle::Reviewed).is_ok());
        assert!(transition_allowed(Lifecycle::Draft, Lifecycle::Final).is_ok());
        assert!(transition_allowed(Lifecycle::Final, Lifecycle::Draft).is_err());
        assert!(transition_allowed(Lifecycle::Reviewed, Lifecycle::Reviewed).is_err());
        assert_eq!(figure.short_id().len(), "fig:".len() + 12);
    }
}
