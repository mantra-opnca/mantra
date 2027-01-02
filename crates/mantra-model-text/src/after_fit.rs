//! The `After fit` rows of a `Build` (issue #516): which figures accompany a fit of the build, and
//! what each reads.
//!
//! ```text
//! After fit plot agreement = builder("goodness-of-fit", source = this fit, against = ipred)
//! After fit plot effects = file("plots/shrinkage.mantra", run = this fit)
//! After fit plotset diagnostics = project("review", bind = {candidate = this fit})
//! ```
//!
//! They are no part of the model, of its fit or of what a build writes: a document says them, and
//! the program that fits it draws them afterwards. Whether a builder takes its arguments, and
//! whether a file or a project has what a row names, is asked of the [`crate::Host`].

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::diagnostic::Range;

/// What of the fit an argument is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OfFit {
    /// `this fit`: the run bundle.
    Bundle,
    /// `model of this fit`: the model file in it.
    Model,
    /// `events of this fit`.
    Events,
}

impl OfFit {
    pub(crate) const ALL: [(Self, &'static str); 3] = [
        (Self::Bundle, "this fit"),
        (Self::Model, "model of this fit"),
        (Self::Events, "events of this fit"),
    ];

    fn words(self) -> &'static str {
        let found = Self::ALL.iter().find(|(part, _)| *part == self);
        found.map_or("this fit", |(_, words)| *words)
    }
}

/// What an argument of a builder is given.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Argument {
    Fit(OfFit),
    /// A word, a number or a text, as written.
    Text(String),
    /// For a flag that may be given more than once.
    List(Vec<String>),
}

/// An argument of a builder by its name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Named {
    pub name: String,
    pub value: Argument,
}

/// Where a figure comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "from")]
pub enum FigureFrom {
    /// A `mantra plot` builder.
    Builder {
        builder: String,
        arguments: Vec<Named>,
    },
    /// A document that is a figure, by its path from this one.
    File {
        path: String,
        /// Its inputs that are given this fit.
        inputs: Vec<String>,
    },
    /// A plotset that a project has on record.
    Project {
        /// Its id or a name of it.
        plotset: String,
        /// The one plot of it that is drawn; absent where all are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plot: Option<String>,
        /// Its sources that are given this fit.
        bind: Vec<String>,
    },
}

/// One `After fit` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AfterFit {
    /// Its name among the build's figures.
    pub name: String,
    #[serde(flatten)]
    pub from: FigureFrom,
    /// The place of its value.
    #[serde(skip)]
    #[schemars(skip)]
    pub range: Range,
}

impl AfterFit {
    /// Whether it needs the fit it accompanies.
    pub fn reads_the_fit(&self) -> bool {
        match &self.from {
            FigureFrom::Builder { arguments, .. } => {
                let mut values = arguments.iter().map(|a| &a.value);
                values.any(|v| matches!(v, Argument::Fit(_)))
            }
            FigureFrom::File { inputs, .. } => !inputs.is_empty(),
            FigureFrom::Project { bind, .. } => !bind.is_empty(),
        }
    }

    /// Whether it needs a project.
    pub fn reads_a_project(&self) -> bool {
        matches!(self.from, FigureFrom::Project { .. })
    }

    /// The row's value in few words, for a list.
    pub fn shown(&self) -> String {
        let fit = |names: &[String]| match names {
            [] => String::new(),
            names => format!(", {} = this fit", names.join(", ")),
        };
        match &self.from {
            FigureFrom::Builder { builder, arguments } => {
                let given = arguments.iter().map(|a| {
                    let value = match &a.value {
                        Argument::Fit(part) => part.words().into(),
                        Argument::Text(text) => text.clone(),
                        Argument::List(all) => all.join(", "),
                    };
                    format!(", {} = {value}", a.name)
                });
                format!("mantra plot {builder}{}", given.collect::<String>())
            }
            FigureFrom::File { path, inputs } => format!("{path}{}", fit(inputs)),
            FigureFrom::Project {
                plotset,
                plot,
                bind,
            } => {
                let what = match plot {
                    Some(plot) => format!("plot {plot} of plotset {plotset}"),
                    None => format!("plotset {plotset}"),
                };
                format!("{what}{}", fit(bind))
            }
        }
    }

    /// A row from what its table gives: the name under `plot` or `plotset`, and the call.
    pub(crate) fn of(item: &Value, range: Range) -> Result<Self, String> {
        let (name, whole) = match (item["plot"].as_str(), item["plotset"].as_str()) {
            (Some(name), _) => (name, false),
            (None, name) => (name.unwrap_or_default(), true),
        };
        let call = &item["call"];
        let of = call["of"].as_str().unwrap_or_default().to_string();
        let given = call["given"].as_array().into_iter().flatten();
        let given = given.map(|one| (one["name"].as_str().unwrap_or_default(), &one["value"]));
        let is_fit = |value: &Value| value["fit"] == "bundle";
        let from = match item["by"].as_str() {
            Some("file") => {
                let mut inputs = Vec::new();
                for (input, value) in given {
                    if !is_fit(value) {
                        return Err(format!(
                            "an input of a figure is given the fit here: `{input} = this fit`"
                        ));
                    }
                    inputs.push(input.to_string());
                }
                FigureFrom::File { path: of, inputs }
            }
            Some("project") => {
                let (mut plot, mut bind) = (None, Vec::new());
                for (argument, value) in given {
                    match (argument, value["each"].as_array()) {
                        ("bind", Some(each)) => {
                            if each.iter().any(|one| !is_fit(&one["value"])) {
                                return Err("a source is bound to the fit here, as in `bind = \
                                            {candidate = this fit}`; every other source stays \
                                            as the plotset has it"
                                    .into());
                            }
                            let names = each.iter().filter_map(|one| one["name"].as_str());
                            bind.extend(names.map(String::from));
                        }
                        ("plot", None) if !whole => {
                            plot = value["text"].as_str().map(String::from);
                        }
                        ("plot", _) if whole => {
                            return Err(format!(
                                "a plotset is drawn whole; for one plot of it write `After fit \
                                 plot {name}`"
                            ))
                        }
                        _ => {
                            return Err(format!(
                                "a project's figures take `plot = \"NAME\"` and `bind = {{SOURCE \
                                 = this fit}}`, and not `{argument}` as it is written"
                            ))
                        }
                    }
                }
                if !whole && plot.is_none() {
                    return Err(format!(
                        "say which plot of `{of}`, as in `plot = \"NAME\"`, or write `After fit \
                         plotset {name}` for all of them"
                    ));
                }
                FigureFrom::Project {
                    plotset: of,
                    plot,
                    bind,
                }
            }
            _ => {
                let mut arguments = Vec::new();
                for (argument, value) in given {
                    let value = argument_of(value).ok_or_else(|| {
                        format!("`{argument}` takes one value or `[A, B]`, and no braces")
                    })?;
                    arguments.push(Named {
                        name: argument.into(),
                        value,
                    });
                }
                FigureFrom::Builder {
                    builder: of,
                    arguments,
                }
            }
        };
        Ok(Self {
            name: name.into(),
            from,
            range,
        })
    }
}

/// An argument from the value of a call, none for one in braces.
fn argument_of(value: &Value) -> Option<Argument> {
    if let Some(all) = value["list"].as_array() {
        let all = all.iter().filter_map(Value::as_str);
        return Some(Argument::List(all.map(String::from).collect()));
    }
    if value["fit"].is_string() {
        return serde_json::from_value(value["fit"].clone())
            .ok()
            .map(Argument::Fit);
    }
    Some(Argument::Text(value["text"].as_str()?.into()))
}
