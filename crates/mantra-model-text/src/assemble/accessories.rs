//! The sections beside the model: requests (`Held parameters`, `Population prior`), recipes
//! (`Create network` and the like) and `Build`, which says which of them go together.
//!
//! Each is read into the document or the operation it is for, and nothing is done with it here:
//! [`crate::builds`] selects and runs them. What is wrong in one is kept apart from the model's
//! own findings, so a broken alternative stops only the builds that select it.

use serde_json::{json, Map, Value};

use super::sections::DEFAULT_SETTINGS;
use super::{Assembler, Section};
use crate::after_fit::AfterFit;
use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::settings::{self, Given, Takes};
use crate::spellings;
use crate::syntax::{is_group_row, pieces, Row};
use crate::vocabulary::{normal, quoted, Accessory, Heading};

/// One thing to hold at the value the model declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Hold {
    Parameter(String),
    /// The variance of one effect.
    Variance(String),
    /// The variances of effects and the covariances among them.
    Effects(Vec<String>),
    /// Every variance and covariance of a block.
    Block(String),
    Covariance([String; 2]),
    Correlation([String; 2]),
}

/// What a section beside the model says.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Content {
    /// The targets in order, each with its place.
    Held(Vec<(Hold, Range)>),
    /// The factors of a `mantra.population-prior` document, each with its place, and what the
    /// document says of the whole.
    Prior(Vec<(Value, Range)>, Value),
    /// The events file, by its path from the document.
    Data(Option<(String, Range)>),
    /// The settings in the order of their rows.
    Settings(Vec<Given>),
    /// A recipe's rows, by the fields of its table.
    Recipe(Value),
}

/// A request or a recipe.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Beside {
    pub kind: Accessory,
    /// None for the request that is about the model itself.
    pub id: Option<String>,
    pub heading: Range,
    /// From the heading to the end of the last row.
    pub extent: Range,
    pub content: Content,
    /// Whether an error stands in it, so nothing may be built of it.
    pub broken: bool,
}

/// One row of a `Build`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Selection {
    pub kind: Accessory,
    /// None for `none`.
    pub name: Option<String>,
    /// `instead of base`: the unnamed request is replaced on purpose.
    pub instead: bool,
    /// `and generated`: with what a recipe holds.
    pub generated: bool,
    pub range: Range,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BuildSection {
    pub id: String,
    pub heading: Range,
    pub extent: Range,
    pub model: Option<(String, Range)>,
    pub selected: Vec<Selection>,
    /// The figures that accompany its fit, in the order of their rows.
    pub after_fit: Vec<AfterFit>,
    pub broken: bool,
}

/// What a `Build` says: its model, what it selects, and the figures after its fit.
type Selected = (Option<(String, Range)>, Vec<Selection>, Vec<AfterFit>);

/// Everything beside the model, as written.
#[derive(Debug, Clone, Default)]
pub(crate) struct Accessories {
    pub sections: Vec<Beside>,
    pub builds: Vec<BuildSection>,
    /// Each `Default build` row: the name and its place.
    pub defaults: Vec<(String, Range)>,
    /// Each `Default settings` row.
    pub default_settings: Vec<(String, Range)>,
    pub diagnostics: Vec<Diagnostic>,
}

/// The rows that begin a factor of a prior, beside its `Group` rows: what the factor is on.
pub(crate) const FACTOR_BEGINS: &[&str] = &[
    "parameter",
    "parameters",
    "effects",
    "concentration",
    "network",
];

/// The rows about a whole prior.
const PRIOR_RECORD: &[&str] = &["description", "provenance", "policy"];

/// Why a prior's rows make no factor: the field at fault where there is one, and what to do.
type Unfit = (Option<&'static str>, String);

impl<'d> Assembler<'d> {
    /// Reads every section beside the model, with its findings apart from the model's.
    pub(super) fn accessories(&mut self, sections: &[Section<'d>]) -> Accessories {
        let found = std::mem::take(&mut self.aside);
        let model = std::mem::replace(&mut self.diagnostics, found);
        let places = std::mem::take(&mut self.places);
        let mut out = Accessories::default();
        for row in std::mem::take(&mut self.preamble) {
            if let Some((name, range)) = row.value.and_then(|v| Some((self.name(v)?, v))) {
                let of_settings = normal(row.key.text(self.clean)) == DEFAULT_SETTINGS;
                if of_settings {
                    out.default_settings.push((name, range));
                } else {
                    out.defaults.push((name, range));
                }
            }
        }
        for section in sections {
            self.seen.clear();
            let heading = section.line.range;
            let last = section.rows.last().map_or(heading.end, |r| r.range.end);
            let extent = Range::new(heading.start, last);
            match section.line.heading {
                Heading::Accessory(kind) => {
                    let content = match kind {
                        Accessory::HeldParameters => Content::Held(self.holds(section)),
                        Accessory::PopulationPrior => {
                            let (factors, record) = self.factors(section);
                            Content::Prior(factors, record)
                        }
                        Accessory::Data => Content::Data(self.data(section)),
                        Accessory::FitSettings => Content::Settings(self.settings(section)),
                        _ => Content::Recipe(self.recipe(kind, section)),
                    };
                    out.sections.push(Beside {
                        kind,
                        id: section.id.clone(),
                        heading,
                        extent,
                        content,
                        broken: self.has_error_in(extent),
                    });
                }
                Heading::Build => {
                    let (model, selected, after_fit) = self.build(section);
                    out.builds.extend(section.id.clone().map(|id| BuildSection {
                        id,
                        heading,
                        extent,
                        model,
                        selected,
                        after_fit,
                        broken: self.has_error_in(extent),
                    }));
                }
                _ => {}
            }
        }
        self.places = places;
        out.diagnostics = std::mem::replace(&mut self.diagnostics, model);
        out
    }

    fn has_error_in(&self, extent: Range) -> bool {
        self.diagnostics.iter().any(|d| {
            d.severity == Severity::Error
                && extent.start <= d.range.start
                && d.range.start <= extent.end
        })
    }

    /// Reads one row by the table of `words` into `into`, or says which rows there are.
    fn accessory_row(&mut self, words: &str, row: &Row, into: &mut Value) {
        if row.problem.is_none() && !self.spelled_row(words, None, None, row, "", into) {
            let keys = self.spelled_keys(words, None);
            let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
            self.unknown_row(row.key, &keys);
        }
    }

    /// A section that says nothing.
    fn nothing(&mut self, section: &Section<'d>, needed: &str) {
        let words = section.line.heading.words();
        self.error(
            "missing_field",
            section.line.range,
            format!("`{words}` needs {needed}"),
        );
    }

    /// The files a `Data` section gives.
    fn data(&mut self, section: &Section<'d>) -> Option<(String, Range)> {
        let mut said = json!({});
        for row in &section.rows {
            self.accessory_row(Accessory::Data.words(), row, &mut said);
        }
        let events = said["events"].as_str().map(String::from);
        if section.rows.is_empty() {
            self.nothing(section, "a row `Events = \"PATH\"`");
        }
        let range = section.rows.first().and_then(|r| r.value)?;
        events.map(|path| (path, range))
    }

    /// The settings of a section, each once but for those that are lists.
    fn settings(&mut self, section: &Section<'d>) -> Vec<Given> {
        let mut out: Vec<Given> = Vec::new();
        for row in section.rows.iter().filter(|r| r.problem.is_none()) {
            let value = row.value.map(|v| v.text(self.clean));
            let given = match settings::read_row(row.key.text(self.clean), value, row.range) {
                Ok(given) => given,
                Err((message, in_key, near)) => {
                    let (code, range) = match row.value {
                        Some(value) if !in_key => ("setting", value),
                        _ => ("unknown_setting", row.key),
                    };
                    let diagnostic = Diagnostic::error(code, range, message);
                    let suggested = |d: Diagnostic, near: String| d.suggest(range, near);
                    self.report(near.into_iter().fold(diagnostic, suggested));
                    continue;
                }
            };
            // What may not be said again: a setting, or the one name or file of a list.
            let item = |g: &Given| {
                let value = g.value.clone().unwrap_or_default();
                match g.setting.takes {
                    Takes::ByName => value.split('=').next().map(String::from),
                    Takes::Files => Some(value),
                    _ => None,
                }
            };
            let again = out
                .iter()
                .find(|g| g.setting == given.setting && item(g) == item(&given));
            if let Some(first) = again {
                let message = format!("`{}` is given twice", row.key.text(self.clean));
                self.diagnostics.push(
                    Diagnostic::error("duplicate_field", row.key, message)
                        .related(first.range, "first given here"),
                );
                continue;
            }
            out.push(given);
        }
        if section.rows.is_empty() {
            self.nothing(section, "a row such as `Max iterations = 100`");
        }
        out
    }

    fn holds(&mut self, section: &Section<'d>) -> Vec<(Hold, Range)> {
        let words = Accessory::HeldParameters.words();
        let mut out = Vec::new();
        for row in &section.rows {
            // Any row may be written again, for one more thing to hold.
            self.seen.clear();
            let mut said = Value::Null;
            self.accessory_row(words, row, &mut said);
            let (Some((kind, _)), Some(value)) =
                (said.as_object().and_then(|o| o.iter().next()), row.value)
            else {
                continue;
            };
            let named = self.names(value);
            let ids = || named.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>();
            let pair = match named.as_slice() {
                [(a, _), (b, _)] => Some([a.clone(), b.clone()]),
                _ => None,
            };
            match (kind.as_str(), pair) {
                ("parameters", _) => {
                    out.extend(named.into_iter().map(|(id, at)| (Hold::Parameter(id), at)));
                }
                ("variances", _) => {
                    out.extend(named.into_iter().map(|(id, at)| (Hold::Variance(id), at)));
                }
                ("effects", _) => out.push((Hold::Effects(ids()), value)),
                ("block", _) => out.extend(ids().pop().map(|id| (Hold::Block(id), value))),
                ("covariance", Some(pair)) => out.push((Hold::Covariance(pair), value)),
                ("correlation", Some(pair)) => out.push((Hold::Correlation(pair), value)),
                _ => self.error(
                    "covariance",
                    value,
                    format!(
                        "`{}` is between two effects, `A, B`",
                        row.key.text(self.clean)
                    ),
                ),
            }
        }
        if section.rows.is_empty() {
            self.nothing(section, "a row such as `Parameter = NAME`");
        }
        out
    }

    /// The factors of a prior, a row that names what a factor is on beginning it, and the rows
    /// about the whole prior.
    fn factors(&mut self, section: &Section<'d>) -> (Vec<(Value, Range)>, Value) {
        let mut groups: Vec<Vec<&'d Row>> = Vec::new();
        let mut record = json!({});
        for row in &section.rows {
            let key = normal(row.key.text(self.clean));
            if PRIOR_RECORD.contains(&key.as_str()) {
                self.accessory_row(Accessory::PopulationPrior.words(), row, &mut record);
                continue;
            }
            let first = |key: &str| FACTOR_BEGINS.contains(&key) || key.starts_with("group ");
            // The groups of one shrinkage prior stand together above its other rows.
            let more = key.starts_with("group ")
                && groups
                    .last()
                    .and_then(|rows| rows.last())
                    .is_some_and(|row| normal(row.key.text(self.clean)).starts_with("group "));
            match groups.last_mut() {
                Some(rows) if !first(&key) || more => rows.push(*row),
                _ => groups.push(vec![*row]),
            }
        }
        if groups.is_empty() {
            self.nothing(section, "a row such as `Parameter = NAME`");
        }
        let mut out = Vec::new();
        for rows in groups {
            self.seen.clear();
            let at = rows[0].range;
            let before = self.diagnostics.len();
            let mut flat = json!({});
            for row in &rows {
                self.accessory_row(Accessory::PopulationPrior.words(), row, &mut flat);
            }
            if self.failed_since(before) {
                continue;
            }
            let fields = flat.as_object().cloned().unwrap_or_default();
            match factor(fields) {
                Ok(value) => out.push((value, at)),
                Err((field, message)) => {
                    let key = |row: &&&Row| normal(row.key.text(self.clean)).replace(' ', "_");
                    let row = field.and_then(|f| rows.iter().find(|r| key(r) == f));
                    let code = match row {
                        Some(_) => "unknown_field",
                        None => "missing_field",
                    };
                    let range = row.map_or(at, |r| r.range);
                    self.error(code, range, message);
                }
            }
        }
        (out, record)
    }

    /// A recipe's rows, held to what it needs.
    fn recipe(&mut self, kind: Accessory, section: &Section<'d>) -> Value {
        let words = kind.words();
        let before = self.diagnostics.len();
        let mut said = json!({});
        if kind == Accessory::ExpandModel {
            self.expansion(section, &mut said);
        } else {
            for row in &section.rows {
                self.accessory_row(words, row, &mut said);
            }
        }
        if self.failed_since(before) {
            return said;
        }
        let needed: &[&str] = match kind {
            Accessory::AddLumped => &[
                "individual_parameter",
                "block",
                "variance",
                "max_groups",
                "trigger",
                "before_first_boundary",
                "sharing",
            ],
            Accessory::CreateNetwork => &["inputs", "outputs", "bias", "method", "replace"],
            Accessory::ExpandModel if said.get("base").is_none() => &["source"],
            _ => &[],
        };
        let missing: Vec<String> = needed
            .iter()
            .filter(|field| said.get(**field).is_none() && said["rule"].get(**field).is_none())
            .filter_map(|field| spellings::title(&[words], field))
            .map(|title| format!("`{title}`"))
            .collect();
        if !missing.is_empty() {
            self.nothing(section, &missing.join(", "));
        } else if kind == Accessory::ConstructFrem
            && said.get("covariates").is_none()
            && said.get("categorical").is_none()
        {
            self.nothing(section, "a `Covariate NAME` or a `Categorical NAME` row");
        }
        self.network_is_called(kind, section, &said);
        if let (Some(names), Some(n)) = (said["names"].as_array(), said["max_groups"].as_u64()) {
            if names.len() as u64 != n {
                let message = format!(
                    "`Occasion effects` names {} effects and `Max occasions` is {n}; name one for \
                     each occasion",
                    names.len()
                );
                self.error("missing_field", section.line.range, message);
            }
        }
        said
    }

    /// The rows of an `Expand model`: a source that says everything, or a base and its calls.
    fn expansion(&mut self, section: &Section<'d>, said: &mut Value) {
        let words = Accessory::ExpandModel.words();
        let mut header = None;
        for row in section.rows.iter().filter(|r| r.problem.is_none()) {
            let text = row.range.text(self.clean);
            if row.value.is_none() && is_group_row(text) {
                let end = row.range.start + text.trim_end_matches(':').trim_end().len();
                let range = Range::new(row.range.start, end);
                header = Some(range);
                let typed = pieces(self.clean, range);
                let call = match typed.as_slice() {
                    [_, module, by, id] if by.text(self.clean).eq_ignore_ascii_case("as") => {
                        self.name(*module).zip(self.name(*id))
                    }
                    _ => {
                        let message =
                            "a call is `Call MODULE as NAME`: the package macro, and what \
                                       begins every name it adds";
                        self.error("unreadable", range, message);
                        None
                    }
                };
                let Some((module, namespace)) = call else {
                    continue;
                };

                let given = said["calls"].as_array().into_iter().flatten();
                let given = given.clone().any(|c| c["namespace"] == *namespace);
                if given {
                    let message = format!("two calls are named `{namespace}`");
                    self.error("duplicate_field", range, message);
                    continue;
                }
                let call = json!({"namespace": namespace, "module": module});
                match said.get_mut("calls").and_then(Value::as_array_mut) {
                    Some(calls) => calls.push(call),
                    None => said["calls"] = json!([call]),
                }
                continue;
            }
            if !self.spelled_row(words, None, header, row, "", said) {
                let keys = self.spelled_keys(words, header);
                let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
                self.unknown_row(row.key, &keys);
            }
        }
        let at = section.line.range;
        let (source, base) = (said.get("source").is_some(), said.get("base").is_some());
        let calls = said.get("calls").is_some_and(Value::is_array);
        if source && (base || calls) {
            let message =
                "`Source` names a file that has the base and its calls; leave `Base` and \
                           `Call` out, or leave `Source` out";
            self.error("recipe", at, message);
        } else if base != calls && !source {
            self.nothing(section, "`Base` and a `Call MODULE as NAME`, or a `Source`");
        }
        let model = self.declared.iter().find(|d| d.class == "model");
        if let Some(named) = said["base"]
            .as_str()
            .filter(|b| model.is_none_or(|m| m.id != *b))
        {
            let message = format!("`Base` names the document's own model, and `{named}` is not it");
            let wrong = Diagnostic::error("undeclared_name", at, message);
            self.report(match model.map(|m| quoted(&m.id)) {
                Some(id) => wrong.suggest(at, id),
                None => wrong,
            });
        }
    }

    /// A network nothing reads would add weights that no record informs.
    fn network_is_called(&mut self, kind: Accessory, section: &Section<'d>, said: &Value) {
        fn calls(value: &Value, id: &str) -> bool {
            match value {
                Value::Object(map) => {
                    map.get("op").is_some_and(|op| op == "network") && map.values().any(|v| v == id)
                        || map.values().any(|v| calls(v, id))
                }
                Value::Array(items) => items.iter().any(|v| calls(v, id)),
                _ => false,
            }
        }
        let (Some(id), Some(replaced)) = (&section.id, said.get("replace")) else {
            return;
        };
        if kind == Accessory::CreateNetwork && !calls(replaced, id) {
            self.error(
                "missing_field",
                section.line.range,
                format!("no `Replace` row calls it; one reads `network({id}, [INPUTS], OUTPUT)`"),
            );
        }
    }

    /// The rows of a `Build`.
    fn build(&mut self, section: &Section<'d>) -> Selected {
        let mut model = None;
        let mut selected = Vec::new();
        let mut after_fit: Vec<AfterFit> = Vec::new();
        for row in &section.rows {
            let mut said = Value::Null;
            // A model's name is read as its heading has it, where any text is a name.
            let plain = row.value.map(|v| v.text(self.clean));
            let plain = plain.filter(|v| !v.starts_with('"'));
            if let (true, Some(id)) = (normal(row.key.text(self.clean)) == "model", plain) {
                if let Some((_, first)) = model {
                    self.diagnostics.push(
                        Diagnostic::error("duplicate_field", row.key, "a build has one model")
                            .related(first, "first given here"),
                    );
                }
                model = Some((id.to_string(), row.range));
                continue;
            }
            self.accessory_row(Heading::Build.words(), row, &mut said);
            if let Some(id) = said["model"].as_str() {
                model = Some((id.to_string(), row.range));
            }
            if let Some(item) = said["after_fit"].get(0) {
                let range = row.value.unwrap_or(row.range);
                match AfterFit::of(item, range) {
                    Err(message) => self.error("after_fit", range, message),
                    Ok(figure) if after_fit.iter().any(|f| f.name == figure.name) => {
                        let message = format!(
                            "this build has a figure `{}` already; give each a name of its own",
                            figure.name
                        );
                        self.error("duplicate_field", row.key, message);
                    }
                    Ok(figure) => after_fit.push(figure),
                }
                continue;
            }
            let item = &said["selected"][0];
            let kind = Accessory::ALL
                .into_iter()
                .find(|a| item["kind"] == a.words().to_lowercase());
            selected.extend(kind.map(|kind| Selection {
                kind,
                name: item["name"].as_str().map(String::from),
                instead: item["instead"] == true,
                generated: item["generated"] == true,
                range: row.value.unwrap_or(row.range),
            }));
        }
        (model, selected, after_fit)
    }
}

/// The fields of one factor, taken as they are used, so what is left over is no part of it.
struct Fields {
    left: Map<String, Value>,
    /// `a normal prior`.
    what: String,
}

impl Fields {
    fn may(&mut self, name: &str) -> Option<Value> {
        self.left.remove(name)
    }

    fn need(&mut self, name: &str) -> Result<Value, Unfit> {
        self.may(name)
            .ok_or_else(|| (None, format!("{} needs `{}`", self.what, title(name))))
    }

    /// The first of `options` that is given, by its name.
    fn one_of(&mut self, options: &[&'static str]) -> Option<(&'static str, Value)> {
        options.iter().find_map(|o| Some((*o, self.may(o)?)))
    }

    /// The mean of a law of one parameter.
    fn single_mean(&mut self) -> Result<Value, Unfit> {
        match self.need("mean")? {
            Value::Array(numbers) if numbers.len() == 1 => Ok(numbers[0].clone()),
            _ => Err((Some("mean"), format!("{} has one mean", self.what))),
        }
    }
}

/// How a prior's field is written.
fn title(field: &str) -> String {
    let words = Accessory::PopulationPrior.words();
    spellings::title(&[words], field).unwrap_or_else(|| field.into())
}

/// One factor of a `mantra.population-prior` document from the rows that say it.
fn factor(flat: Map<String, Value>) -> Result<Value, Unfit> {
    let law = flat.get("distribution").and_then(Value::as_str);
    let Some(law) = law.map(String::from) else {
        return Err((None, "a prior needs `Distribution`".into()));
    };
    let phrase = law.replace('_', " ").replace("wishart", "Wishart");
    let phrase = match law.as_str() {
        "dirichlet" => "Dirichlet".to_string(),
        "bayesian_group_lasso" => "Bayesian group LASSO".to_string(),
        _ => phrase,
    };
    let article = if law.starts_with('i') { "an" } else { "a" };
    let mut f = Fields {
        left: flat,
        what: format!("{article} {phrase} prior"),
    };
    f.may("distribution");
    let mut out = json!({});
    match law.as_str() {
        "flat" => {
            out["kind"] = json!("flat");
            match f.one_of(&["parameter", "parameters", "effects"]) {
                Some(("parameter", id)) => out["parameters"] = json!([id]),
                Some((many, ids)) => out[many] = ids,
                None => return Err((None, format!("{} needs `Parameters`", f.what))),
            }
        }
        "multivariate_normal" => {
            out["kind"] = json!("multivariate_normal");
            out["parameters"] = f.need("parameters")?;
            out["mean"] = f.need("mean")?;
            let (which, matrix) = f.one_of(&["covariance", "precision"]).ok_or_else(|| {
                let message = format!("{} needs `Covariance` or `Precision`", f.what);
                (None, message)
            })?;
            out[which] = matrix;
            for optional in ["precision_multiplier", "charts"] {
                if let Some(value) = f.may(optional) {
                    out[optional] = value;
                }
            }
        }
        "inverse_wishart" => {
            out["kind"] = json!("inverse_wishart");
            out["effects"] = f.need("effects")?;
            if let Some(block) = f.may("block") {
                out["block"] = block;
            }
            let df = f.need("degrees_of_freedom")?;
            out["input"] = match f.one_of(&["mode", "omega_prior"]) {
                Some(("mode", m)) => json!({"convention": "mode", "matrix": m, "df": df}),
                Some((_, m)) => json!({"convention": "nwpri", "omega_p": m, "df": df}),
                None => {
                    let message = format!("{} needs `Mode` or `Omega prior`", f.what);
                    return Err((None, message));
                }
            };
        }
        // Laws whose rows are their fields: what each needs, then what it may have.
        "dirichlet"
        | "ordered_normal"
        | "latent_loadings"
        | "network_roughness"
        | "regularized_horseshoe"
        | "bayesian_group_lasso" => {
            let (needed, optional): (&[&str], &[&str]) = match law.as_str() {
                "dirichlet" => (&["concentration"], &[]),
                "ordered_normal" => (&["parameters", "mean", "sd"], &[]),
                "latent_loadings" => (&["effects", "sd"], &[]),
                "network_roughness" => (&["network", "output", "lines", "tau"], &["weight_sd"]),
                "regularized_horseshoe" => (&["groups", "global", "local", "slab"], &["units"]),
                _ => (&["groups", "rate"], &["units"]),
            };
            out["kind"] = json!(law);
            for field in needed {
                out[field] = f.need(field)?;
            }
            for field in optional {
                if let Some(value) = f.may(field) {
                    out[field] = value;
                }
            }
            if law == "ordered_normal" && out["sd"].is_number() {
                out["sd"] = json!([out["sd"]]);
            }
            if law == "latent_loadings" && !out["sd"].is_number() {
                return Err((Some("sd"), format!("{} has one SD", f.what)));
            }
            let mut groups = out["groups"].as_array().into_iter().flatten();
            if let Some(group) = groups.find(|g| g.get("parameters").is_none()) {
                let id = group["id"].as_str().unwrap_or_default();
                let message = format!("the group `{id}` needs `Group {id} = PARAMETERS`");
                return Err((None, message));
            }
        }
        scalar => {
            out["kind"] = json!("scalar");
            out["parameter"] = f.need("parameter")?;
            out["family"] = family(scalar, &mut f)?;
            if let Some(chart) = f.may("chart") {
                out["chart"] = chart;
            }
        }
    }
    if MEASURED.contains(&law.as_str()) {
        // The two measures give different estimates, so neither is assumed.
        out["measure"] = f.may("measure").ok_or_else(|| {
            let message = "say what the density is on: `Measure = natural`, the parameter's own \
                           value, or `Measure = chart`, the coordinate it is fitted on";
            (None, message.to_string())
        })?;
    }
    if MEASURED.contains(&law.as_str()) && law != "flat" {
        if let Some(support) = f.may("support") {
            out["support"] = support;
        }
    }
    if let Some(extra) = f.left.keys().next() {
        let known = PRIOR_FIELDS.iter().find(|k| *k == extra).copied();
        let message = format!(
            "`{}` does not go with the other rows of {}",
            title(extra),
            f.what
        );
        return Err((known, message));
    }
    Ok(out)
}

/// The laws whose density is on one of two scales, which the document then says.
const MEASURED: &[&str] = &[
    "normal",
    "lognormal",
    "student_t",
    "beta",
    "inverse_gamma",
    "multivariate_normal",
    "flat",
];

/// The fields of [`Unfit`], which are static words.
const PRIOR_FIELDS: &[&str] = &[
    "parameter",
    "parameters",
    "effects",
    "block",
    "measure",
    "chart",
    "charts",
    "mean",
    "sd",
    "variance",
    "precision",
    "historical_se",
    "lower",
    "upper",
    "probability",
    "mu",
    "sigma",
    "median",
    "gsd",
    "degrees_of_freedom",
    "location",
    "scale",
    "alpha",
    "beta",
    "covariance",
    "precision_multiplier",
    "mode",
    "omega_prior",
    "support",
    "concentration",
    "network",
    "output",
    "tau",
    "weight_sd",
    "units",
    "global",
    "local",
    "slab",
    "rate",
];

/// The law of one parameter.
fn family(law: &str, f: &mut Fields) -> Result<Value, Unfit> {
    let mut out = json!({ "kind": law });
    match law {
        "normal" => {
            out["mean"] = f.single_mean()?;
            out["dispersion"] = match f.one_of(&["sd", "variance", "precision", "historical_se"]) {
                Some(("historical_se", x)) => {
                    json!({"historical_se": {"value": x, "as": "prior_sd"}})
                }
                Some((_, Value::Array(_))) => {
                    return Err((Some("sd"), format!("{} has one SD", f.what)));
                }
                Some((which, x)) => json!({ which: x }),
                None => {
                    let ends = ["lower", "upper", "probability"].map(|k| f.may(k));
                    let [Some(lower), Some(upper), Some(probability)] = ends else {
                        let message = format!(
                            "{} needs `SD`, `Variance`, `Precision`, `Historical SE`, or `Lower`, \
                             `Upper` and `Probability`",
                            f.what
                        );
                        return Err((None, message));
                    };
                    json!({"interval": {"lower": lower, "upper": upper, "probability": probability}})
                }
            };
        }
        "lognormal" => {
            let pair = if f.left.contains_key("median") {
                ["median", "gsd"]
            } else {
                ["mu", "sigma"]
            };
            for field in pair {
                out[field] = f.may(field).ok_or_else(|| {
                    let message =
                        format!("{} needs `Mu` and `Sigma`, or `Median` and `GSD`", f.what);
                    (None, message)
                })?;
            }
        }
        "student_t" => {
            out["nu"] = f.need("degrees_of_freedom")?;
            out["location"] = f.need("location")?;
            let (which, x) = f.one_of(&["scale", "sd"]).ok_or_else(|| {
                let message = format!("{} needs `Scale` or `SD`", f.what);
                (None, message)
            })?;
            if x.is_array() {
                return Err((Some("sd"), format!("{} has one SD", f.what)));
            }
            out["dispersion"] = json!({ which: x });
        }
        _ => {
            out["alpha"] = f.need("alpha")?;
            out["beta"] = f.need("beta")?;
        }
    }
    Ok(out)
}
