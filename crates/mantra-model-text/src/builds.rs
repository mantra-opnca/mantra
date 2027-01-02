//! Which model, requests and recipes go together, and building one such selection.
//!
//! [`settle`] reads the `Build` sections against what the document declares and gives the targets:
//! `base`, the model with its unnamed requests, and one for each `Build`. Every target starts at
//! the model as written; none starts at another, whatever their order in the file.
//! [`Analysis::build`] runs one of them, and [`Analysis::check_builds`] says what is wrong with
//! any without running a recipe.
//!
//! What this crate does not own is asked of a [`Host`]: the macro expander, the FREM construction
//! and the check of a prior.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{ModelPackage, ScientificModel};
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::Serialize;
use serde_json::{json, Value};

use crate::after_fit::AfterFit;
use crate::analysis::Analysis;
use crate::assemble::{Accessories, Beside, Content, Hold, Selection};
use crate::composition::{Child, Composed};
use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::extension::{Extension, Generated, Written};
use crate::settings::{resolve, Effective, Given, Override, DEFAULT_SET};
use crate::spellings;
use crate::vocabulary::{nearest, quoted, Accessory};

/// The model as written with its unnamed requests.
pub const BASE: &str = "base";
/// What a `Build` row says to leave an unnamed request out.
const NONE: &str = "none";

/// What a build asks of the program that runs it.
pub trait Host {
    /// The prior `document` in its own form, where it can be used on `package` with `held` held. It
    /// has the `factors` and no version.
    fn prior(
        &self,
        package: &ModelPackage,
        held: Option<&HeldParameterRequest>,
        document: &Value,
    ) -> Result<Value, String>;

    /// The expansion of the model source at `path`, as the document writes it.
    fn expand(&self, path: &str) -> Result<Expansion, String>;

    /// Whether the caller gave events, for a construction whose document names none.
    fn has_events(&self) -> bool;

    /// The FREM package `request` constructs from `package` and the events: those at `events`, a
    /// path of the document, or the caller's. The request is whole but for the version of its form,
    /// which is the host's to give.
    fn construct_frem(
        &self,
        package: &ModelPackage,
        request: &Value,
        events: Option<&str>,
    ) -> Result<Construction, String>;

    /// Whether `mantra fit` takes these arguments together, by its own reading of them. Their paths
    /// are the document's.
    fn settings(&self, _arguments: &[String]) -> Result<(), String> {
        Ok(())
    }

    /// Whether the figure an `After fit` row asks for can be made, as far as that is known without
    /// the fit: the builder takes its arguments, or the file is a figure with such inputs.
    fn after_fit(&self, _figure: &AfterFit) -> Result<(), String> {
        Ok(())
    }

    /// The model in the file at `path`, as a composition writes it. A file that is being read for
    /// the same composition already is refused, since it would be read for ever.
    fn child(&self, _path: &str) -> Result<Child, String> {
        Err("no files are read here".into())
    }

    /// The package macros `calls` names, called on `base` in their order.
    fn expand_calls(&self, _base: &ModelPackage, _calls: &Value) -> Result<Expansion, String> {
        Err("no package macro is run here".into())
    }

    /// The extensions of the language every document may use.
    fn bundled(&self) -> Vec<Extension> {
        Vec::new()
    }

    /// The extension a `Use DSL extension` row names.
    fn extension(&self, _id: &str) -> Result<Extension, String> {
        Err("no extension is read here".into())
    }

    /// The core rows a call of an extension's declaration stands for.
    fn expand_call(
        &self,
        _extension: &str,
        _declaration: &str,
        _arguments: &Value,
    ) -> Result<Vec<Written>, String> {
        Err("no extension is run here".into())
    }
}

/// A model source expanded.
#[derive(Debug, Clone)]
pub struct Expansion {
    /// The package the source pins and expands.
    pub base: ModelPackage,
    pub package: ModelPackage,
    pub report: Value,
}

/// A FREM construction.
#[derive(Debug, Clone)]
pub struct Construction {
    pub package: ModelPackage,
    pub held: Option<HeldParameterRequest>,
    pub report: Value,
}

/// A build with every name in it resolved: places in [`Accessories::sections`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Target {
    pub name: String,
    /// The `Build` heading, or the start of the text for the base.
    pub heading: Range,
    pub held: Option<(usize, Range)>,
    pub prior: Option<(usize, Range)>,
    pub data: Option<(usize, Range)>,
    /// The set a `Fit settings` row names, `None` in it for the common settings alone.
    pub settings: Option<(Option<usize>, Range)>,
    /// `and generated`: with what a recipe holds.
    pub generated: bool,
    /// In the order of the rows, which is the order they run in.
    pub recipes: Vec<(usize, Range)>,
    /// Whether an error stands in its section or in one it selects.
    pub broken: bool,
}

/// The targets of a document, with what is wrong in how they are written.
#[derive(Debug, Clone, Default)]
pub(crate) struct Targets {
    pub targets: Vec<Target>,
    /// The name `Default build` gives, where it gives one that exists.
    pub default: Option<String>,
    /// The set `Default settings` names, `None` in it for the common settings alone.
    pub default_settings: Option<Option<usize>>,
}

/// What to build, and how it is to be fitted.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuildRequest<'a> {
    /// None for the one built where none is named.
    pub build: Option<&'a str>,
    /// The set of fit settings, [`DEFAULT_SET`] for the common ones alone; none for the build's own.
    pub settings: Option<&'a str>,
    /// What the caller gave by flag, which stands over the document.
    pub flags: &'a [Override],
}

/// How a set of fit settings came to be the one in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SetChosenBy {
    /// The caller named it.
    Name,
    /// The build's `Fit settings` row names it.
    Build,
    /// `Default settings` names it.
    Default,
    /// Nothing names one: the common settings alone.
    Common,
}

/// How a build is fitted.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Settings {
    /// [`DEFAULT_SET`] for the common settings alone.
    pub set: String,
    pub chosen_by: SetChosenBy,
    /// Every setting the document or the caller gives; MANTRA's defaults hold for the rest.
    pub values: Vec<Effective>,
}

/// Which events something reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "from", content = "path")]
pub enum EventsFrom {
    /// Those the document names, by their path from it.
    Document(String),
    /// Those the caller gave.
    Caller,
}

/// How a build came to be the one built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChosenBy {
    /// The caller named it.
    Name,
    /// `Default build` names it.
    Default,
    /// Nothing names another: the model as written.
    Base,
    /// The document says no model of its own and has one build.
    Only,
}

/// Something a recipe added to the model, with what it is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Created {
    pub id: String,
    /// `random effect`, `population parameter` and the like.
    pub class: String,
    pub role: String,
    /// The recipe's section.
    pub by: String,
}

/// What a builder wrote about its own work.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// `model_expansion` or `frem_construction`.
    pub role: &'static str,
    pub by: String,
    pub document: Value,
}

/// One recipe run: the model it was given and the model it made.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Its section.
    pub by: String,
    pub given: ModelPackage,
    pub made: ModelPackage,
    /// The authoring operations it is, where it is made of them alone.
    pub operations: Vec<TransformOperation>,
    /// The place of its report among the build's.
    pub report: Option<usize>,
    /// Whether it read the events.
    pub reads_events: bool,
}

/// One build, made.
#[derive(Debug, Clone, PartialEq)]
pub struct Built {
    pub target: String,
    pub chosen_by: ChosenBy,
    pub package: ModelPackage,
    /// What each recipe did, in the order they ran: the first is given the model as written.
    pub steps: Vec<Step>,
    pub held: Option<HeldParameterRequest>,
    pub prior: Option<Value>,
    /// How the model as written was made, where the document is a composition.
    pub composition: Option<Composed>,
    /// The document in core rows, where it is written with extensions.
    pub core: Option<String>,
    /// The extensions it is written with, by id.
    pub extensions: Vec<String>,
    /// The sections that made it, recipes first.
    pub sections: Vec<String>,
    /// The model sources read, as the document writes their paths.
    pub sources: Vec<String>,
    /// The events a recipe read.
    pub read_events: Option<EventsFrom>,
    /// The events the document gives a fit.
    pub data: Option<String>,
    pub settings: Settings,
    pub created: Vec<Created>,
    pub reports: Vec<Report>,
    /// The figures that accompany its fit. Nothing that is built says them.
    pub after_fit: Vec<AfterFit>,
}

/// Why nothing was built.
#[derive(Debug, Clone, PartialEq)]
pub enum BuildRefusal {
    /// The selection itself: no such build, or an input is missing. A sentence.
    Selection(String),
    /// What is wrong in the document.
    Findings(Vec<Diagnostic>),
}

/// One line of `mantra dsl builds`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Listed {
    pub build: String,
    /// Whether it is built where no build is named.
    pub default: bool,
    pub model: String,
    pub accessories: Vec<String>,
    /// What a recipe reads beside the document.
    pub inputs: Vec<String>,
    /// The set of fit settings it takes where the caller names none, where the document has any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<String>,
    /// The figures that accompany its fit.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub after_fit: Vec<AfterFit>,
    /// Whether the document has an error that stops it.
    pub broken: bool,
}

/// `Held parameters theory`, or `Held parameters` for the unnamed one.
fn section_name(section: &Beside) -> String {
    let words = section.kind.words();
    match &section.id {
        Some(id) => format!("{words} {}", quoted(id)),
        None => words.into(),
    }
}

/// Reads the builds of a document. What is wrong is added to the accessories' findings.
pub(crate) fn settle(accessories: &mut Accessories, model: Option<&str>) -> Targets {
    let mut found = std::mem::take(&mut accessories.diagnostics);
    let a = &*accessories;
    names_are_free(a, &mut found);
    let mut out = Targets::default();
    let unnamed = |kind: Accessory| a.find(kind, None);
    if model.is_some() {
        let of = |kind| unnamed(kind).map(|i| (i, a.sections[i].heading));
        out.targets.push(Target {
            name: BASE.into(),
            heading: Range::new(0, 0),
            held: of(Accessory::HeldParameters),
            prior: of(Accessory::PopulationPrior),
            data: of(Accessory::Data),
            settings: None,
            generated: false,
            recipes: Vec::new(),
            broken: false,
        });
    }
    let mut used: BTreeSet<usize> = Accessory::ALL.into_iter().filter_map(unnamed).collect();
    for build in &a.builds {
        let before = found.len();
        if let Some((name, range)) = &build.model {
            if model != Some(name) {
                let known = match model {
                    Some(id) => format!("the document's model is `{id}`"),
                    None => "the document says no model of its own".into(),
                };
                found.push(Diagnostic::error(
                    "unknown_build",
                    *range,
                    format!("`{name}` is not a model here; {known}"),
                ));
            }
        }
        let mut target = Target {
            name: build.id.clone(),
            heading: build.heading,
            held: None,
            prior: None,
            data: None,
            settings: None,
            generated: false,
            recipes: Vec::new(),
            broken: build.broken,
        };
        for kind in Accessory::ALL {
            let rows: Vec<&Selection> = build.selected.iter().filter(|s| s.kind == kind).collect();
            if kind.is_recipe() {
                continue;
            }
            if let [first, second, ..] = rows.as_slice() {
                let message = format!("a build has one `{}`", kind.words());
                found.push(
                    Diagnostic::error("duplicate_field", second.range, message)
                        .related(first.range, "first given here"),
                );
            }
            if kind == Accessory::FitSettings {
                let row = rows
                    .first()
                    .and_then(|r| Some((r.name.as_deref()?, r.range)));
                target.settings = row.and_then(|(name, at)| {
                    Some((
                        settings_named(a, name, at)
                            .map_err(|d| found.push(*d))
                            .ok()?,
                        at,
                    ))
                });
                continue;
            }
            let chosen = request(a, kind, rows.first().copied(), &mut found);
            let chosen = chosen.map(|(i, at)| (i, at.unwrap_or(build.heading)));
            match kind {
                Accessory::HeldParameters => {
                    target.generated = rows.first().is_some_and(|r| r.generated);
                    target.held = chosen;
                }
                Accessory::Data => target.data = chosen,
                _ => target.prior = chosen,
            }
        }
        for row in build.selected.iter().filter(|s| s.kind.is_recipe()) {
            let name = row.name.as_deref();
            let Some(at) = a.find(row.kind, name) else {
                found.push(unknown_section(a, row));
                continue;
            };
            if let Some((_, first)) = target.recipes.iter().find(|(i, _)| *i == at) {
                let message = format!("`{}` runs once in a build", section_name(&a.sections[at]));
                found.push(
                    Diagnostic::error("duplicate_field", row.range, message)
                        .related(*first, "first given here"),
                );
                continue;
            }
            target.recipes.push((at, row.range));
        }
        held_with_generated(a, &target, &mut found);
        used.extend(target.sections());
        // A section whose builds do not read is still selected by them.
        used.extend(
            build
                .selected
                .iter()
                .filter_map(|s| a.find(s.kind, s.name.as_deref())),
        );
        target.broken |= found.len() > before;
        out.targets.push(target);
    }
    for target in &mut out.targets {
        let broken = target.sections().any(|i| a.sections[i].broken);
        target.broken |= broken;
    }
    for (i, section) in a.sections.iter().enumerate() {
        // A set of settings is the caller's to name, so one no build names is not idle.
        let may_be_idle = section.kind != Accessory::FitSettings;
        if may_be_idle && !used.contains(&i) && section.id.is_some() && !section.broken {
            found.push(Diagnostic::new(
                Severity::Warning,
                "unselected",
                section.heading,
                format!(
                    "no build selects this; add `{} = {}` under a `Build NAME`",
                    section.kind.words(),
                    quoted(section.id.as_deref().unwrap_or_default())
                ),
            ));
        }
    }
    out.default = default(a, &out.targets, &mut found);
    out.default_settings = default_settings(a, &mut found);
    accessories.diagnostics = found;
    out
}

/// Reports a name given twice, and one that means something else in a `Build`.
fn names_are_free(a: &Accessories, found: &mut Vec<Diagnostic>) {
    let sections = a.sections.iter().map(|s| {
        let words = s.kind.words();
        (words, s.id.as_deref(), s.heading)
    });
    let builds = a
        .builds
        .iter()
        .map(|b| ("Build", Some(b.id.as_str()), b.heading));
    let mut seen: BTreeMap<(&str, Option<&str>), Range> = BTreeMap::new();
    for (words, id, heading) in sections.chain(builds) {
        if let Some(id) = id.filter(|id| [BASE, NONE].contains(id)) {
            let message = match id {
                BASE => "`base` is the model as written with its unnamed requests",
                _ => "`none` leaves an unnamed request out",
            };
            found.push(Diagnostic::error(
                "reserved_name",
                heading,
                format!("{message}; use another name"),
            ));
        }
        if id == Some(DEFAULT_SET) && words == Accessory::FitSettings.words() {
            let message = "`default` is the common settings alone; use another name";
            found.push(Diagnostic::error("reserved_name", heading, message));
        }
        if let Some(first) = seen.insert((words, id), heading) {
            let (code, message) = match id {
                Some(id) => (
                    "duplicate_declaration",
                    format!("there is a `{words} {}` already", quoted(id)),
                ),
                None => (
                    "duplicate_section",
                    format!("there is an unnamed `{words}` already; give each a name"),
                ),
            };
            found.push(Diagnostic::error(code, heading, message).related(first, "it is here"));
        }
    }
}

/// The set of settings `name` is, none for the common ones alone.
fn settings_named(
    a: &Accessories,
    name: &str,
    at: Range,
) -> Result<Option<usize>, Box<Diagnostic>> {
    if name == DEFAULT_SET {
        return Ok(None);
    }
    if let Some(found) = a.find(Accessory::FitSettings, Some(name)) {
        return Ok(Some(found));
    }
    let known = a.sets();
    let message = format!(
        "there are no `Fit settings {}`; there is {}",
        quoted(name),
        known.join(", ")
    );
    let mut diagnostic = Diagnostic::error("unknown_settings", at, message);
    for near in nearest(name, known.iter().map(String::as_str)) {
        diagnostic = diagnostic.suggest(at, quoted(&near));
    }
    Err(Box::new(diagnostic))
}

/// The one set a document may make its default.
fn default_settings(a: &Accessories, found: &mut Vec<Diagnostic>) -> Option<Option<usize>> {
    if let [(_, first), (_, second), ..] = a.default_settings.as_slice() {
        let message = "a document has one default set of settings";
        found.push(
            Diagnostic::error("duplicate_field", *second, message)
                .related(*first, "first given here"),
        );
        return None;
    }
    let (name, range) = a.default_settings.first()?;
    settings_named(a, name, *range)
        .map_err(|d| found.push(*d))
        .ok()
}

/// The request of `kind` a build has: the one its row names, or the unnamed one it inherits. Its
/// place is the row's, and none where it is inherited.
fn request(
    a: &Accessories,
    kind: Accessory,
    row: Option<&Selection>,
    found: &mut Vec<Diagnostic>,
) -> Option<(usize, Option<Range>)> {
    let inherited = a.find(kind, None);
    let Some(row) = row else {
        return inherited.map(|i| (i, None));
    };
    let name = row.name.as_deref()?;
    if name == BASE {
        if inherited.is_none() {
            let message = format!("there is no unnamed `{}` to take", kind.words());
            found.push(Diagnostic::error("unknown_section", row.range, message));
        }
        return inherited.map(|i| (i, Some(row.range)));
    }
    let Some(at) = a.find(kind, Some(name)) else {
        found.push(unknown_section(a, row));
        return None;
    };
    match inherited {
        Some(first) if !row.instead => {
            let words = kind.words();
            let generated = if row.generated { " and generated" } else { "" };
            found.push(
                Diagnostic::error(
                    "inherited",
                    row.range,
                    format!(
                        "every build has the unnamed `{words}`; say that this one replaces it, or \
                         give it a name"
                    ),
                )
                .related(a.sections[first].heading, "the unnamed one is here")
                .suggest(
                    row.range,
                    format!("{} instead of base{generated}", quoted(name)),
                ),
            );
        }
        None if row.instead => {
            let message = format!(
                "there is no unnamed `{}` to stand instead of; write the name alone",
                kind.words()
            );
            found.push(
                Diagnostic::error("inherited", row.range, message).suggest(row.range, quoted(name)),
            );
        }
        _ => {}
    }
    Some((at, Some(row.range)))
}

/// A row that selects a section the document does not have.
fn unknown_section(a: &Accessories, row: &Selection) -> Diagnostic {
    let name = row.name.as_deref().unwrap_or_default();
    let words = row.kind.words();
    let known: Vec<&str> = a
        .sections
        .iter()
        .filter(|s| s.kind == row.kind)
        .filter_map(|s| s.id.as_deref())
        .collect();
    if let Some(other) = a.sections.iter().find(|s| s.id.as_deref() == Some(name)) {
        let message = format!("`{name}` is a `{}`, not a `{words}`", other.kind.words());
        return Diagnostic::error("wrong_class", row.range, message)
            .related(other.heading, "it is declared here");
    }
    let choices = match known.as_slice() {
        [] => "the document has none".into(),
        names => format!("there is {}", names.join(", ")),
    };
    let mut diagnostic = Diagnostic::error(
        "unknown_section",
        row.range,
        format!("there is no `{words} {}`; {choices}", quoted(name)),
    );
    for near in nearest(name, known) {
        diagnostic = diagnostic.suggest(row.range, quoted(&near));
    }
    diagnostic
}

/// A FREM construction may hold what it adds. An author's own holds stand beside those only where
/// the build says so, since a request has one source otherwise.
fn held_with_generated(a: &Accessories, target: &Target, found: &mut Vec<Diagnostic>) {
    let maker = target
        .recipes
        .iter()
        .find(|(i, _)| holds_what_it_adds(&a.sections[*i]));
    match (maker, target.held) {
        (Some((recipe, _)), Some((held, at))) if !target.generated => {
            let name = a.sections[held].id.as_deref().map_or(BASE.into(), quoted);
            let mut diagnostic = Diagnostic::error(
                "generated",
                at,
                "this build holds what a recipe adds and has holds of its own; say that it has \
                 both",
            )
            .related(a.sections[*recipe].heading, "the recipe is here")
            .related(a.sections[held].heading, "the other holds are here");
            let both = format!("{name} and generated");
            if at == target.heading {
                diagnostic.message.push_str(&format!(
                    ": `{} = {both}`",
                    Accessory::HeldParameters.words()
                ));
            } else {
                diagnostic = diagnostic.suggest(at, both);
            }
            found.push(diagnostic);
        }
        (None, Some((_, at))) if target.generated => found.push(Diagnostic::error(
            "generated",
            at,
            "no recipe of this build holds anything; write the name alone",
        )),
        _ => {}
    }
}

/// Whether a FREM construction is told to hold something.
fn holds_what_it_adds(section: &Beside) -> bool {
    let Content::Recipe(said) = &section.content else {
        return false;
    };
    section.kind == Accessory::ConstructFrem
        && (said["hold_means"] == true || said["hold_response_covariance"] == true)
}

/// The one default a document may declare.
fn default(a: &Accessories, targets: &[Target], found: &mut Vec<Diagnostic>) -> Option<String> {
    if let [(_, first), (_, second), ..] = a.defaults.as_slice() {
        found.push(
            Diagnostic::error(
                "duplicate_field",
                *second,
                "a document has one default build",
            )
            .related(*first, "first given here"),
        );
        return None;
    }
    let (name, range) = a.defaults.first()?;
    if targets.iter().any(|t| t.name == *name) {
        return Some(name.clone());
    }
    let known: Vec<&str> = targets.iter().map(|t| t.name.as_str()).collect();
    let mut diagnostic = Diagnostic::error(
        "unknown_build",
        *range,
        format!("there is no build `{name}`; there is {}", known.join(", ")),
    );
    for near in nearest(name, known) {
        diagnostic = diagnostic.suggest(*range, quoted(&near));
    }
    found.push(diagnostic);
    None
}

impl Accessories {
    fn find(&self, kind: Accessory, id: Option<&str>) -> Option<usize> {
        self.sections
            .iter()
            .position(|s| s.kind == kind && s.id.as_deref() == id)
    }

    /// Every set of settings by name, the common ones first.
    fn sets(&self) -> Vec<String> {
        let named = self
            .sections
            .iter()
            .filter(|s| s.kind == Accessory::FitSettings);
        let named = named.filter_map(|s| s.id.clone());
        std::iter::once(DEFAULT_SET.to_string())
            .chain(named)
            .collect()
    }

    /// The settings of the section at `at`, none where there is no such section.
    fn given(&self, at: Option<usize>) -> &[Given] {
        match at.map(|i| &self.sections[i].content) {
            Some(Content::Settings(rows)) => rows,
            _ => &[],
        }
    }

    /// Whether a target begins by calling package macros on the model as written.
    pub(crate) fn expands(&self, target: &Target) -> bool {
        let first = target.recipes.first().map(|(i, _)| &self.sections[*i]);
        first.is_some_and(|section| {
            matches!(&section.content, Content::Recipe(said) if said.get("base").is_some())
        })
    }

    /// What is wrong in the sections a target is made of, its own included.
    fn findings_of(&self, target: &Target) -> Vec<Diagnostic> {
        let own = self.builds.iter().filter(|b| b.id == target.name);
        let mut extents: Vec<Range> = own.map(|b| b.extent).collect();
        extents.extend(target.sections().map(|i| self.sections[i].extent));
        self.errors_in(&extents)
    }

    /// The errors that stand in any of `extents`.
    fn errors_in(&self, extents: &[Range]) -> Vec<Diagnostic> {
        let inside = |d: &&Diagnostic| {
            d.severity == Severity::Error
                && extents
                    .iter()
                    .any(|e| e.start <= d.range.start && d.range.start <= e.end)
        };
        self.diagnostics.iter().filter(inside).cloned().collect()
    }
}

impl Target {
    /// Every section it selects, by place.
    fn sections(&self) -> impl Iterator<Item = usize> + '_ {
        let requests = self.held.iter().chain(&self.prior).chain(&self.data);
        self.recipes.iter().chain(requests).map(|(i, _)| *i)
    }
}

impl Hold {
    /// The target as the held-parameter request has it, in `model`.
    fn target(&self, model: &ScientificModel) -> Result<HeldTarget, String> {
        let id = |text: &String| SemanticId(text.clone());
        let block = |effects: &[&String]| -> Result<SemanticId, String> {
            for effect in effects {
                let declared = model.random_effects.iter();
                if !declared.flat_map(|b| &b.effects).any(|e| e.0 == **effect) {
                    return Err(format!(
                        "nothing in the built model is a random effect `{effect}`"
                    ));
                }
            }
            let one = model
                .random_effects
                .iter()
                .find(|b| effects.iter().all(|e| b.effects.contains(&id(e))));
            one.map(|b| b.id.clone()).ok_or_else(|| {
                let names: Vec<&str> = effects.iter().map(|e| e.as_str()).collect();
                format!("{} are not effects of one block", names.join(" and "))
            })
        };
        Ok(match self {
            Self::Parameter(name) => HeldTarget::Parameter { id: id(name) },
            Self::Variance(effect) => HeldTarget::RandomEffectGroup {
                block: block(&[effect])?,
                effects: vec![id(effect)],
            },
            Self::Effects(effects) => HeldTarget::RandomEffectGroup {
                block: block(&effects.iter().collect::<Vec<_>>())?,
                effects: effects.iter().map(id).collect(),
            },
            Self::Block(name) => {
                let mut blocks = model.random_effects.iter();
                let found = blocks.find(|b| b.id.0 == *name).ok_or_else(|| {
                    format!("nothing in the built model is a random-effect block `{name}`")
                })?;
                HeldTarget::RandomEffectGroup {
                    block: found.id.clone(),
                    effects: found.effects.clone(),
                }
            }
            Self::Covariance([a, b]) => HeldTarget::CovarianceCell {
                block: block(&[a, b])?,
                effects: [id(a), id(b)],
            },
            Self::Correlation([a, b]) => HeldTarget::CorrelationCell {
                block: block(&[a, b])?,
                effects: [id(a), id(b)],
            },
        })
    }

    /// The target in few words, for a list.
    fn shown(&self) -> String {
        match self {
            Self::Parameter(id) => id.clone(),
            Self::Variance(id) => format!("variance {id}"),
            Self::Effects(ids) => format!("effects {}", ids.join(", ")),
            Self::Block(id) => format!("block {id}"),
            Self::Covariance([a, b]) => format!("covariance {a}, {b}"),
            Self::Correlation([a, b]) => format!("correlation {a}, {b}"),
        }
    }
}

/// Every declared id of a model by class, in order.
fn declared(model: &Value) -> Vec<(&'static str, String)> {
    let list = |at: &Value| at.as_array().cloned().unwrap_or_default();
    let id = |at: &Value| at["id"].as_str().unwrap_or_default().to_string();
    let mut out = Vec::new();
    for (key, class) in [
        ("parameters", "population parameter"),
        ("individual_parameters", "individual parameter"),
        ("random_effects", "random-effect block"),
        ("components", "component"),
        ("endpoints", "measurement"),
        ("networks", "network"),
        ("iov_lumped", "lumped occasion variability"),
    ] {
        for item in list(&model[key]) {
            out.push((class, id(&item)));
            for effect in list(&item["effects"]) {
                let effect = effect.as_str().unwrap_or_default().to_string();
                out.push(("random effect", effect));
            }
        }
    }
    out
}

/// What the model says an id is for, where a recipe's own declaration says it.
fn role(model: &Value, class: &str, id: &str) -> String {
    for lumped in model["iov_lumped"].as_array().into_iter().flatten() {
        let mut effects = lumped["group_etas"].as_array().into_iter().flatten();
        if let Some(n) = effects.position(|e| *e == id) {
            let parameter = lumped["parameter"].as_str().unwrap_or_default();
            return format!("occasion {} of {parameter}", n + 1);
        }
    }
    for network in model["networks"].as_array().into_iter().flatten() {
        let inputs = network["inputs"].as_array().map_or(0, Vec::len);
        let mut width = inputs;
        for (l, layer) in network["layers"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let slot = |key: &str| {
                let mut slots = layer[key].as_array().into_iter().flatten();
                slots.position(|s| s["parameter"] == id)
            };
            if let Some(n) = slot("weights") {
                let (unit, from) = (n / width.max(1) + 1, n % width.max(1));
                let from = match (l, network["inputs"][from]["id"].as_str()) {
                    (0, Some(input)) => format!("input {input}"),
                    _ => format!("unit {} of layer {l}", from + 1),
                };
                return format!("weight of layer {}, unit {unit}, on {from}", l + 1);
            }
            if let Some(n) = slot("bias") {
                return format!("bias of layer {}, unit {}", l + 1, n + 1);
            }
            width = layer["width"].as_u64().unwrap_or(1) as usize;
        }
    }
    for covariate in model["frem"]["covariates"].as_array().into_iter().flatten() {
        let name = covariate["covariate"].as_str().unwrap_or_default();
        if covariate["effect"] == id {
            return format!("the Gaussian coordinate of {name}");
        }
        if covariate["mean"] == id {
            return format!("the mean of {name}'s coordinate");
        }
    }
    class.into()
}

impl Analysis {
    /// The target `selection` names, or the one that is built where it names none.
    fn target(&self, selection: Option<&str>) -> Result<(&Target, ChosenBy), String> {
        let Targets {
            targets, default, ..
        } = &self.targets;
        let known = || {
            let names: Vec<&str> = targets.iter().map(|t| t.name.as_str()).collect();
            names.join(", ")
        };
        let of = |name: &str| targets.iter().find(|t| t.name == name);
        if let Some(name) = selection {
            let found = of(name).map(|t| (t, ChosenBy::Name));
            return found.ok_or_else(|| {
                if targets.is_empty() {
                    format!("there is no build `{name}`; the document has none")
                } else {
                    format!("there is no build `{name}`; there is {}", known())
                }
            });
        }
        if !self.accessories.defaults.is_empty() {
            let name = default.as_deref().and_then(of);
            return name
                .map(|t| (t, ChosenBy::Default))
                .ok_or_else(|| "the default build is not one of the document's".into());
        }
        if let Some(base) = of(BASE) {
            return Ok((base, ChosenBy::Base));
        }
        match targets.as_slice() {
            [only] => Ok((only, ChosenBy::Only)),
            [] => Err("the document says no model and has no build".into()),
            _ => Err(format!(
                "the document says no model of its own, so name what to build: --build with one \
                 of {}",
                known()
            )),
        }
    }

    /// Every build with what it is made of, from the document alone.
    pub fn builds(&self) -> Vec<Listed> {
        let selected = self.target(None).ok().map(|(t, _)| t.name.clone());
        let sections = &self.accessories.sections;
        let model = self.package.as_ref().map(|p| &p.scientific_model.id.0);
        let listed = |target: &Target| {
            let mut parts: Vec<String> = Vec::new();
            let mut inputs = Vec::new();
            if let Some(model) = model.or(self.model_id.as_ref()) {
                parts.push(model.clone());
            }
            for (i, _) in &target.recipes {
                let section = &sections[*i];
                let id = section.id.as_deref().unwrap_or_default();
                match section.kind {
                    Accessory::ConstructFrem => {
                        parts.push("FREM".into());
                        inputs.push(match self.events_of(target, section) {
                            Some(path) => format!("events ({path})"),
                            None => "events".into(),
                        });
                    }
                    Accessory::AddLumped => parts.push(format!("occasions {id}")),
                    Accessory::CreateNetwork => parts.push(format!("network {id}")),
                    _ => {
                        parts.push(format!("expansion {id}"));
                        if let Content::Recipe(said) = &section.content {
                            inputs.extend(said["source"].as_str().map(String::from));
                            let calls = said["calls"].as_array().into_iter().flatten();
                            let modules = calls.filter_map(|c| c["module"].as_str());
                            inputs.extend(modules.map(|m| format!("package macro {m}")));
                        }
                    }
                }
            }
            let mut held: Vec<String> = Vec::new();
            if let Some((i, _)) = target.held {
                if let Content::Held(rows) = &sections[i].content {
                    held.extend(rows.iter().map(|(hold, _)| hold.shown()));
                }
            }
            if target
                .recipes
                .iter()
                .any(|(i, _)| holds_what_it_adds(&sections[*i]))
            {
                held.push("generated".into());
            }
            let mut accessories = Vec::new();
            if !held.is_empty() {
                accessories.push(format!("held ({})", held.join(", ")));
            }
            if let Some((i, _)) = target.prior {
                let id = sections[i].id.as_deref();
                accessories.push(id.map_or("prior".into(), |id| format!("prior ({id})")));
            }
            Listed {
                build: target.name.clone(),
                default: selected.as_ref() == Some(&target.name),
                model: parts.join(" + "),
                accessories,
                inputs,
                settings: self.has_settings().then(|| self.set_of(target, None).0),
                after_fit: self.after_fit_of(&target.name).to_vec(),
                broken: target.broken,
            }
        };
        self.targets.targets.iter().map(listed).collect()
    }

    /// What is wrong beside the model: in how the sections and builds are written, and in the
    /// requests of every build that has no recipe. A build that has one is checked whole when it
    /// is built, since a check runs no recipe, and says so in a note.
    pub fn check_builds(&self, host: &dyn Host) -> Vec<Diagnostic> {
        let mut out = self.accessories.diagnostics.clone();
        for diagnostic in self.check_settings(host) {
            if !out.contains(&diagnostic) {
                out.push(diagnostic);
            }
        }
        for build in self.accessories.builds.iter().filter(|b| !b.broken) {
            for figure in &build.after_fit {
                if let Err(message) = host.after_fit(figure) {
                    out.push(Diagnostic::error("after_fit", figure.range, message));
                }
            }
        }
        for target in &self.targets.targets {
            if target.broken {
                continue;
            }
            if !target.recipes.is_empty() {
                out.push(Diagnostic::new(
                    Severity::Note,
                    "not_run",
                    target.heading,
                    format!(
                        "a check runs no recipe; `mantra dsl build --build {}` does, and checks \
                         the model it gives",
                        quoted(&target.name)
                    ),
                ));
                continue;
            }
            let Some(package) = self.package.as_ref().filter(|_| self.compiled.is_some()) else {
                continue;
            };
            if let Err(found) = self.requests(target, package, None, host) {
                for diagnostic in found {
                    // What the base has, each build that takes it over has too.
                    if !out.contains(&diagnostic) {
                        out.push(diagnostic);
                    }
                }
            }
        }
        let mut out = self.placed(out);
        out.sort_by_key(|d| (d.range.start, d.severity));
        out
    }

    /// Findings at the places the author wrote, those of generated rows too.
    fn placed(&self, found: Vec<Diagnostic>) -> Vec<Diagnostic> {
        let place = |d| match &self.generated {
            Some(generated) => Generated::place(generated, d),
            None => d,
        };
        found.into_iter().map(place).collect()
    }

    /// Builds the target `selection` names, or the default, under its own fit settings.
    pub fn build(&self, selection: Option<&str>, host: &dyn Host) -> Result<Built, BuildRefusal> {
        let request = BuildRequest {
            build: selection,
            ..BuildRequest::default()
        };
        self.build_with(&request, host)
    }

    /// Builds what `request` names.
    pub fn build_with(
        &self,
        request: &BuildRequest<'_>,
        host: &dyn Host,
    ) -> Result<Built, BuildRefusal> {
        self.make(request, host).map_err(|refusal| match refusal {
            BuildRefusal::Findings(found) => BuildRefusal::Findings(self.placed(found)),
            other => other,
        })
    }

    fn make(&self, request: &BuildRequest<'_>, host: &dyn Host) -> Result<Built, BuildRefusal> {
        let selection = request.build;
        let (target, chosen_by) = self.target(selection).map_err(|message| {
            // A default that names nothing is an error with a place.
            let wrong = self.accessories.diagnostics.iter().filter(|d| {
                let given = self.accessories.defaults.iter();
                given.clone().any(|(_, range)| *range == d.range)
            });
            match wrong.cloned().collect::<Vec<_>>() {
                found if selection.is_none() && !found.is_empty() => BuildRefusal::Findings(found),
                _ => BuildRefusal::Selection(message),
            }
        })?;
        if self.has_errors() {
            // A recipe that is not read may be what would have completed the model.
            let mut found = self.diagnostics.clone();
            found.extend(self.accessories.findings_of(target));
            return Err(BuildRefusal::Findings(found));
        }
        if target.broken {
            return Err(BuildRefusal::Findings(self.accessories.findings_of(target)));
        }
        if let Some(refusal) = &self.draft {
            if !self.accessories.expands(target) {
                return Err(BuildRefusal::Findings(vec![refusal.clone()]));
            }
        }
        let sections = &self.accessories.sections;
        let mut events = target.recipes.iter().map(|(i, _)| &sections[*i]);
        let reader = events.find(|s| s.kind == Accessory::ConstructFrem);
        let read_events = reader.map(|section| match self.events_of(target, section) {
            Some(path) => EventsFrom::Document(path),
            None => EventsFrom::Caller,
        });
        if let Some(section) = reader.filter(|_| read_events == Some(EventsFrom::Caller)) {
            if !host.has_events() {
                return Err(BuildRefusal::Selection(format!(
                    "the build `{}` reads the events in `{}`; add --events EVENTS.json, or an \
                     `Events` row to it or to `Data`",
                    target.name,
                    section_name(section)
                )));
            }
        }
        // Before anything is built, since a fit that cannot start needs no model.
        let settings = self.settings(target, request, host)?;
        let mut made = Made::default();
        let mut package = self.package.clone();
        let mut generated = None;
        for (at, row) in &target.recipes {
            let section = &sections[*at];
            let refused = |message: String| {
                let place = Diagnostic::error("recipe", section.heading, message)
                    .related(*row, format!("the build `{}` selects it", target.name));
                BuildRefusal::Findings(vec![place])
            };
            let from = match &read_events {
                Some(EventsFrom::Document(path)) => Some(path.as_str()),
                _ => None,
            };
            let before = package.as_ref();
            let reports = made.reports.len();
            let ran = run_recipe(section, before, from, host, &mut generated, &mut made)
                .map_err(refused)?;
            let next = ran.made;
            made.steps.push(Step {
                by: section_name(section),
                given: ran.given,
                made: next.clone(),
                operations: ran.operations,
                report: (made.reports.len() > reports).then_some(reports),
                reads_events: section.kind == Accessory::ConstructFrem,
            });
            let ids = |p: &ModelPackage| {
                serde_json::to_value(&p.scientific_model).expect("a model serializes")
            };
            let after = ids(&next);
            let known: BTreeSet<_> = package.iter().flat_map(|p| declared(&ids(p))).collect();
            // An expansion of a pinned model adds only what its base did not have, which its own
            // report lists.
            if section.kind != Accessory::ExpandModel {
                for (class, id) in declared(&after) {
                    if !known.contains(&(class, id.clone())) {
                        made.created.push(Created {
                            role: role(&after, class, &id),
                            id,
                            class: class.into(),
                            by: section_name(section),
                        });
                    }
                }
            }
            made.sections.push(section_name(section));
            package = Some(next);
        }
        let Some(package) = package else {
            let message = format!("the build `{}` has no model", target.name);
            return Err(BuildRefusal::Selection(message));
        };
        let (held, prior) = self
            .requests(target, &package, generated, host)
            .map_err(BuildRefusal::Findings)?;
        for (at, _) in target.held.iter().chain(&target.prior) {
            made.sections.push(section_name(&sections[*at]));
        }
        Ok(Built {
            target: target.name.clone(),
            chosen_by,
            package,
            steps: made.steps,
            held,
            prior,
            composition: self.composed.clone(),
            core: self.core().map(String::from),
            extensions: self.calls().iter().map(|c| c.extension.clone()).collect(),
            sections: made.sections,
            sources: made.sources,
            read_events,
            data: self.data_of(target),
            settings,
            created: made.created,
            reports: made.reports,
            after_fit: self.after_fit_of(&target.name).to_vec(),
        })
    }

    /// The `After fit` rows of the build `name`; the model as written has none.
    fn after_fit_of(&self, name: &str) -> &[AfterFit] {
        let build = self.accessories.builds.iter().find(|b| b.id == name);
        build.map_or(&[], |b| &b.after_fit)
    }

    /// The build `selection` names, or the one that is fitted where it names none, with the figures
    /// that accompany its fit. Nothing is built.
    pub fn after_fit(&self, selection: Option<&str>) -> Result<(&str, &[AfterFit]), BuildRefusal> {
        let (target, _) = self.target(selection).map_err(BuildRefusal::Selection)?;
        if target.broken {
            return Err(BuildRefusal::Findings(self.accessories.findings_of(target)));
        }
        Ok((&target.name, self.after_fit_of(&target.name)))
    }

    /// The events file of a target's `Data`.
    fn data_of(&self, target: &Target) -> Option<String> {
        let (at, _) = target.data?;
        match &self.accessories.sections[at].content {
            Content::Data(events) => events.as_ref().map(|(path, _)| path.clone()),
            _ => None,
        }
    }

    /// The events a recipe reads: its own row's, or the `Data` of the target.
    fn events_of(&self, target: &Target, recipe: &Beside) -> Option<String> {
        let own = match &recipe.content {
            Content::Recipe(said) => said["events"].as_str().map(String::from),
            _ => None,
        };
        own.or_else(|| self.data_of(target))
    }

    fn has_settings(&self) -> bool {
        let mut sections = self.accessories.sections.iter();
        sections.any(|s| s.kind == Accessory::FitSettings)
    }

    /// Every set of fit settings by name, the common ones first; none where the document has none.
    pub fn sets(&self) -> Vec<String> {
        if self.has_settings() {
            self.accessories.sets()
        } else {
            Vec::new()
        }
    }

    /// The set in force for a target, by name and place, where the caller names `chosen` or none.
    fn set_of(
        &self,
        target: &Target,
        chosen: Option<(String, Option<usize>)>,
    ) -> (String, SetChosenBy, Option<usize>) {
        let a = &self.accessories;
        let named = |at: Option<usize>| {
            let id = at.and_then(|i| a.sections[i].id.clone());
            id.unwrap_or_else(|| DEFAULT_SET.into())
        };
        match (chosen, target.settings, self.targets.default_settings) {
            (Some((name, at)), _, _) => (name, SetChosenBy::Name, at),
            (None, Some((at, _)), _) => (named(at), SetChosenBy::Build, at),
            (None, None, Some(at)) => (named(at), SetChosenBy::Default, at),
            (None, None, None) => (DEFAULT_SET.into(), SetChosenBy::Common, None),
        }
    }

    /// How a target is fitted, by what the caller names and gives over the document.
    fn settings(
        &self,
        target: &Target,
        request: &BuildRequest<'_>,
        host: &dyn Host,
    ) -> Result<Settings, BuildRefusal> {
        let a = &self.accessories;
        let chosen = match request.settings {
            None => None,
            Some(name) => {
                let at = settings_named(a, name, Range::new(0, 0));
                let at = at.map_err(|d| BuildRefusal::Selection(d.message))?;
                Some((name.to_string(), at))
            }
        };
        if chosen.is_none() && target.settings.is_none() && self.targets.default_settings.is_none()
        {
            // A `Default settings` row that names nothing is never passed over.
            if let [(_, range), ..] = a.default_settings.as_slice() {
                let wrong = a.diagnostics.iter().filter(|d| d.range == *range);
                return Err(BuildRefusal::Findings(wrong.cloned().collect()));
            }
        }
        let (set, chosen_by, at) = self.set_of(target, chosen);
        let common = a.find(Accessory::FitSettings, None);
        let broken: Vec<Diagnostic> = [common, at]
            .into_iter()
            .flatten()
            .filter(|i| a.sections[*i].broken)
            .flat_map(|i| a.errors_in(&[a.sections[i].extent]))
            .collect();
        if !broken.is_empty() {
            return Err(BuildRefusal::Findings(broken));
        }
        let named = at.map(|i| (set.as_str(), a.given(Some(i))));
        let values = resolve(a.given(common), named, request.flags).map_err(|found| {
            if found.iter().all(|d| d.range == Range::new(0, 0)) {
                let said: Vec<String> = found.into_iter().map(|d| d.message).collect();
                return BuildRefusal::Selection(said.join("; "));
            }
            BuildRefusal::Findings(found)
        })?;
        host.settings(&arguments(&values))
            .map_err(BuildRefusal::Selection)?;
        Ok(Settings {
            set,
            chosen_by,
            values,
        })
    }

    /// What is wrong in the values of each set over the common ones, whichever builds name it.
    fn check_settings(&self, host: &dyn Host) -> Vec<Diagnostic> {
        let a = &self.accessories;
        let common = a.find(Accessory::FitSettings, None);
        let is_whole = |at: Option<usize>| at.is_none_or(|i| !a.sections[i].broken);
        if !self.has_settings() || !is_whole(common) {
            return Vec::new();
        }
        let named = a.sections.iter().enumerate();
        let named = named.filter(|(_, s)| s.kind == Accessory::FitSettings && s.id.is_some());
        let sets = std::iter::once(None).chain(named.map(|(i, _)| Some(i)));
        let mut out: Vec<Diagnostic> = Vec::new();
        for at in sets.filter(|at| is_whole(*at)) {
            let id = at.and_then(|i| a.sections[i].id.as_deref());
            let set = id.map(|id| (id, a.given(at)));
            let found = match resolve(a.given(common), set, &[]) {
                Err(found) => found,
                Ok(values) => match host.settings(&arguments(&values)) {
                    Ok(()) => Vec::new(),
                    Err(message) => {
                        let place = at.or(common).map(|i| a.sections[i].heading);
                        let place = place.unwrap_or(Range::new(0, 0));
                        vec![Diagnostic::error("settings", place, message)]
                    }
                },
            };
            // What is wrong in the common settings is wrong under every set.
            for diagnostic in found {
                let same = |d: &Diagnostic| d.message == diagnostic.message;
                if !out.iter().any(same) {
                    out.push(diagnostic);
                }
            }
        }
        out
    }

    /// The requests of a target against the model it builds. An error is placed at the row at
    /// fault, with the build that selects it.
    fn requests(
        &self,
        target: &Target,
        package: &ModelPackage,
        generated: Option<HeldParameterRequest>,
        host: &dyn Host,
    ) -> Result<(Option<HeldParameterRequest>, Option<Value>), Vec<Diagnostic>> {
        let sections = &self.accessories.sections;
        let model = &package.scientific_model;
        let selected = |diagnostic: Diagnostic, at: Range| {
            if at == target.heading || target.name == BASE {
                return diagnostic;
            }
            diagnostic.related(at, format!("the build `{}` selects it", target.name))
        };
        let mut found = Vec::new();
        let mut targets = generated.map_or(Vec::new(), |request| request.held);
        let mut rows: &[(Hold, Range)] = &[];
        if let Some((i, at)) = target.held {
            if let Content::Held(said) = &sections[i].content {
                rows = said;
            }
            let own: Vec<_> = rows.iter().map(|(hold, _)| hold.target(model)).collect();
            for (result, (_, range)) in own.iter().zip(rows) {
                if let Err(message) = result {
                    let diagnostic = Diagnostic::error("held", *range, message);
                    found.push(selected(diagnostic, at));
                }
            }
            if !found.is_empty() {
                return Err(found);
            }
            let own: Vec<HeldTarget> = own.into_iter().flatten().collect();
            let resolve = |targets: Vec<HeldTarget>| {
                resolve_held_parameters(model, &HeldParameterRequest::new(targets))
                    .map_err(|e| e.to_string())
            };
            targets.extend(own.iter().cloned());
            if let Err(message) = resolve(targets.clone()) {
                // The row that cannot stand alone is the one at fault; else it is all of them.
                let alone = own.iter().zip(rows).find_map(|(one, (_, range))| {
                    let message = resolve(vec![one.clone()]).err()?;
                    Some((*range, message))
                });
                let (range, message) = alone.unwrap_or((sections[i].heading, message));
                let diagnostic = Diagnostic::error("held", range, message);
                return Err(vec![selected(diagnostic, at)]);
            }
        }
        let held = (!targets.is_empty()).then(|| HeldParameterRequest::new(targets));
        let Some((i, at)) = target.prior else {
            return Ok((held, None));
        };
        let Content::Prior(factors, record) = &sections[i].content else {
            return Ok((held, None));
        };
        for (factor, range) in factors {
            let ids = factor["parameters"].as_array().into_iter().flatten();
            let groups = factor["groups"].as_array().into_iter().flatten();
            let grouped = groups.flat_map(|g| g["parameters"].as_array().into_iter().flatten());
            for id in ids.chain(factor.get("parameter")).chain(grouped) {
                let on = |hold: &Hold| matches!(hold, Hold::Parameter(name) if id == name);
                if let Some((_, held_at)) = rows.iter().find(|(hold, _)| on(hold)) {
                    let id = id.as_str().unwrap_or_default();
                    let message =
                        format!("`{id}` is held in this build, so no prior can act on it");
                    let place = if target.name == BASE { *range } else { at };
                    let mut diagnostic = Diagnostic::error("held_prior", place, message);
                    if place != *range {
                        diagnostic = diagnostic.related(*range, "the prior is here");
                    }
                    found.push(diagnostic.related(*held_at, "it is held here"));
                }
            }
        }
        if !found.is_empty() {
            return Err(found);
        }
        let all: Vec<Value> = factors.iter().map(|(f, _)| f.clone()).collect();
        let of = |factors: &[Value]| {
            let mut document = record.clone();
            document["factors"] = json!(factors);
            document
        };
        match host.prior(package, held.as_ref(), &of(&all)) {
            Ok(document) => Ok((held, Some(document))),
            Err(message) => {
                let alone = factors.iter().zip(&all).find_map(|((_, range), one)| {
                    let one = of(std::slice::from_ref(one));
                    let message = host.prior(package, held.as_ref(), &one).err()?;
                    Some((*range, message))
                });
                let (range, message) = alone.unwrap_or((sections[i].heading, message));
                let diagnostic = Diagnostic::error("prior", range, message);
                Err(vec![selected(diagnostic, at)])
            }
        }
    }
}

/// The words of a command that give `values`, with the document's own paths.
fn arguments(values: &[Effective]) -> Vec<String> {
    values
        .iter()
        .flat_map(|v| v.words(str::to_string))
        .collect()
}

/// What the recipes of one build did, as they run.
#[derive(Default)]
struct Made {
    steps: Vec<Step>,
    sections: Vec<String>,
    sources: Vec<String>,
    created: Vec<Created>,
    reports: Vec<Report>,
}

/// What a recipe was given and made.
struct Ran {
    given: ModelPackage,
    made: ModelPackage,
    operations: Vec<TransformOperation>,
}

/// The model a recipe gives from `before`.
fn run_recipe(
    section: &Beside,
    before: Option<&ModelPackage>,
    events: Option<&str>,
    host: &dyn Host,
    generated: &mut Option<HeldParameterRequest>,
    made: &mut Made,
) -> Result<Ran, String> {
    let Content::Recipe(said) = &section.content else {
        return Err("this is no recipe".into());
    };
    let id = section.id.clone().unwrap_or_default();
    if section.kind == Accessory::ExpandModel {
        if said.get("base").is_some() {
            let before = before.ok_or("there is no model for this recipe to change")?;
            let expansion = host.expand_calls(before, &said["calls"])?;
            made.reports.push(Report {
                role: "model_expansion",
                by: section_name(section),
                document: expansion.report,
            });
            return Ok(Ran {
                given: before.clone(),
                made: expansion.package,
                operations: Vec::new(),
            });
        }
        let source = said["source"].as_str().unwrap_or_default();
        let expansion = host.expand(source)?;
        let digest = |p: &ModelPackage| p.canonical_digest().map_err(|e| e.to_string());
        if let Some(before) = before {
            if digest(before)? != digest(&expansion.base)? {
                return Err(format!(
                    "{source} expands the model it pins, `{}`, and that is not the model this \
                     recipe is given; pin the package `mantra dsl build` writes for this document, \
                     or leave the `Model` out and let the source give it",
                    expansion.base.scientific_model.id.0
                ));
            }
        }
        made.sources.push(source.into());
        made.reports.push(Report {
            role: "model_expansion",
            by: section_name(section),
            document: expansion.report,
        });
        return Ok(Ran {
            given: before.cloned().unwrap_or(expansion.base),
            made: expansion.package,
            operations: Vec::new(),
        });
    }
    let before = before.ok_or("there is no model for this recipe to change")?;
    if section.kind == Accessory::ConstructFrem {
        let construction = host.construct_frem(before, &frem_request(said), events)?;
        *generated = construction.held;
        made.reports.push(Report {
            role: "frem_construction",
            by: section_name(section),
            document: construction.report,
        });
        return Ok(Ran {
            given: before.clone(),
            made: construction.package,
            operations: Vec::new(),
        });
    }
    let mut fields = said.as_object().cloned().unwrap_or_default();
    let names = fields.remove("names");
    let replaced = fields.remove("replace");
    fields.insert("id".into(), json!(id));
    let lumped = section.kind == Accessory::AddLumped;
    let word = if lumped {
        "add_iov_lumped"
    } else {
        "add_network"
    };
    fields.insert("kind".into(), json!(word));
    let operation: TransformOperation = serde_json::from_value(fields.into())
        .map_err(|e| missing_row(section.kind, &e.to_string()))?;
    let mut operations = vec![operation];
    let mut package = applied(before, &operations)?;
    if let Some(names) = names.as_ref().and_then(Value::as_array) {
        // The names the operation gave are read back from what it declared.
        let lumped = package.scientific_model.iov_lumped.iter();
        let lumped = lumped.rev().find(|l| l.id.0 == id);
        let effects = lumped.map(|l| l.group_etas.clone()).unwrap_or_default();
        let renames: Vec<TransformOperation> = effects
            .iter()
            .zip(names)
            .map(|(from, to)| {
                serde_json::from_value(json!({
                    "kind": "rename", "class": "random_effect", "from": from.0, "to": to,
                }))
                .expect("a rename")
            })
            .collect();
        package = applied(&package, &renames)?;
        operations.extend(renames);
    }
    let calls: Vec<TransformOperation> = replaced
        .iter()
        .flat_map(|r| r.as_array().into_iter().flatten())
        .map(|call| {
            let mut call = call.clone();
            call["kind"] = json!("set_expression");
            serde_json::from_value(call).map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    if !calls.is_empty() {
        package = applied(&package, &calls)?;
        operations.extend(calls);
    }
    Ok(Ran {
        given: before.clone(),
        made: package,
        operations,
    })
}

/// A field an operation lacks, by the row that gives it.
fn missing_row(kind: Accessory, message: &str) -> String {
    let field = message
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split('`').next());
    let title = field.and_then(|f| spellings::title(&[kind.words()], f));
    title.map_or(message.into(), |title| format!("this needs `{title}`"))
}

/// The package after operations whose result compiles.
fn applied(
    before: &ModelPackage,
    operations: &[TransformOperation],
) -> Result<ModelPackage, String> {
    let bytes = serde_json::to_vec(before).expect("a package serializes");
    let after = apply_operations(&bytes, operations, Gate::Compile).map_err(|e| e.message)?;
    serde_json::from_slice(&after.bytes).map_err(|e| e.to_string())
}

/// The request `mantra frem construct` reads, from a recipe's rows.
fn frem_request(said: &Value) -> Value {
    let mut request = said.clone();
    if let Some(fields) = request.as_object_mut() {
        // Which events it reads is the build's to say, not the request's.
        fields.remove("events");
    }
    if request.get("covariates").is_none() {
        request["covariates"] = json!([]);
    }
    for covariate in request["covariates"].as_array_mut().into_iter().flatten() {
        let unit = covariate["unit"]["symbol"].clone();
        let fields = covariate.as_object_mut().expect("a covariate");
        fields.remove("unit");
        if !unit.is_null() {
            fields.insert("unit".into(), unit);
        }
    }
    if let Some(interactions) = request["interactions"].as_array_mut() {
        for interaction in interactions {
            *interaction = interaction["covariates"].clone();
        }
    } else if let Some(fields) = request.as_object_mut() {
        fields.remove("interactions");
    }
    request
}
