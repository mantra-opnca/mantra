//! The words a document is written with: its headings, and the readable spelling of the grammar's
//! own field names and words.
//!
//! A heading names a section of the grammar. A field or word is never listed here: its spelling
//! is computed from the grammar's (`dose_compartment` is `Dose compartment`, `proportional_normal`
//! is `proportional normal`), so a kind added to the grammar can be written the day it exists.

/// What a heading opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Heading {
    Model,
    /// Models of other files put together as one.
    Composition,
    /// A summary of one child's output that another reads, in a composition.
    Exposure,
    /// Population parameters of one role, the grammar's word for it.
    Parameters(&'static str),
    /// A random-effect block drawn per subject.
    SubjectVariability,
    /// A random-effect block at a level its rows state.
    Variability,
    IndividualParameters,
    /// A structural component whose rows state its type.
    Component,
    /// A `generic_ode` component.
    DifferentialEquations,
    Inputs,
    Outputs,
    Covariates,
    Observe,
    /// What the package carries beside the model.
    PackageMetadata,
    /// A declaration written as its grammar's fields.
    Declaration(&'static Declaration),
    /// A request or a recipe, which is no part of the model.
    Accessory(Accessory),
    /// What to build: the model with the requests and recipes it names.
    Build,
    /// A section of a document that is a figure, and no model (issue #516).
    Plot(PlotHeading),
}

/// The sections of a document that begins with `Plot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlotHeading {
    /// The figure: its title, axes and what is said of it as a whole.
    Plot,
    /// A table of values.
    Table,
    /// Marks drawn from a table.
    Layer,
    /// Panels wrapped into columns.
    FacetWrap,
    /// Panels on rows and columns.
    FacetGrid,
}

impl PlotHeading {
    pub const ALL: [PlotHeading; 5] = [
        Self::Plot,
        Self::Table,
        Self::Layer,
        Self::FacetWrap,
        Self::FacetGrid,
    ];

    pub fn words(self) -> &'static str {
        match self {
            Self::Plot => "Plot",
            Self::Table => "Table",
            Self::Layer => "Layer",
            Self::FacetWrap => "Facet wrap",
            Self::FacetGrid => "Facet grid",
        }
    }
}

/// What a document says beside its model: requests about it, and recipes that change it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Accessory {
    HeldParameters,
    PopulationPrior,
    /// The files the document is about.
    Data,
    /// How a build is fitted.
    FitSettings,
    AddLumped,
    CreateNetwork,
    ExpandModel,
    ConstructFrem,
}

impl Accessory {
    pub const ALL: [Accessory; 8] = [
        Self::HeldParameters,
        Self::PopulationPrior,
        Self::Data,
        Self::FitSettings,
        Self::AddLumped,
        Self::CreateNetwork,
        Self::ExpandModel,
        Self::ConstructFrem,
    ];

    /// The heading's words, which are also the key of the `Build` row that selects one.
    pub fn words(self) -> &'static str {
        match self {
            Self::HeldParameters => "Held parameters",
            Self::PopulationPrior => "Population prior",
            Self::Data => "Data",
            Self::FitSettings => "Fit settings",
            Self::AddLumped => "Add lumped occasion variability",
            Self::CreateNetwork => "Create network",
            Self::ExpandModel => "Expand model",
            Self::ConstructFrem => "Construct FREM",
        }
    }

    /// Whether it is a recipe, which changes the model and runs only when it is built. A request,
    /// the data and the settings leave the model as it is.
    pub fn is_recipe(self) -> bool {
        !matches!(
            self,
            Self::HeldParameters | Self::PopulationPrior | Self::Data | Self::FitSettings
        )
    }
}

/// A section of the model that is one declaration, or a list of them, given field by field.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Declaration {
    pub words: &'static str,
    /// The section's key in the scientific model.
    pub key: &'static str,
    /// The grammar definition of one declaration.
    pub definition: &'static str,
    /// Whether the section is a list of declarations.
    pub list: bool,
    /// Whether a declaration has an id, given in its heading.
    pub id: bool,
}

/// A section that is a list of declarations with ids, as most are.
const fn list(words: &'static str, key: &'static str, definition: &'static str) -> Declaration {
    Declaration {
        words,
        key,
        definition,
        list: true,
        id: true,
    }
}

/// Every section written field by field.
pub static DECLARATIONS: &[Declaration] = &[
    list(
        "Parameter relation",
        "parameter_relations",
        "ParameterRelation",
    ),
    list(
        "Bounded variability",
        "bounded_variability",
        "BoundedVariabilityDeclaration",
    ),
    list(
        "Random effect transform",
        "random_effect_transforms",
        "RandomEffectTransformDeclaration",
    ),
    list(
        "Lumped occasion variability",
        "iov_lumped",
        "IovLumpedDeclaration",
    ),
    list(
        "Residual effect",
        "residual_effects",
        "ResidualEffectBinding",
    ),
    list("Network", "networks", "NetworkDeclaration"),
    list(
        "Hidden Markov chain",
        "hidden_markov_chains",
        "HiddenMarkovChain",
    ),
    list("Processed value", "processed_values", "ProcessedValue"),
    list(
        "Model event register",
        "model_event_registers",
        "ModelEventRegister",
    ),
    list("Model event", "model_events", "ModelEventRule"),
    list("Spatial field", "spatial_fields", "SpatialField"),
    Declaration {
        words: "Population mixture",
        key: "population_mixture",
        definition: "PopulationMixture",
        list: false,
        id: true,
    },
    Declaration {
        words: "Gauss-Hermite cohort",
        key: "gauss_hermite_cohort",
        definition: "GaussHermiteCohort",
        list: false,
        id: true,
    },
    Declaration {
        words: "Dose values",
        key: "dose_values",
        definition: "DoseValueSources",
        list: false,
        id: false,
    },
    Declaration {
        words: "FREM",
        key: "frem",
        definition: "FremDeclaration",
        list: false,
        id: false,
    },
    Declaration {
        words: "Unit definitions",
        key: "unit_definitions",
        definition: "UnitDefinitions",
        list: false,
        id: false,
    },
];

/// Every parameter role with its heading.
pub const ROLES: &[(&str, &str)] = &[
    ("structural", "Structural parameters"),
    ("residual", "Residual parameters"),
    ("covariate_mean", "Covariate mean parameters"),
    ("covariate_level_shift", "Covariate level shift parameters"),
    ("covariate_cell_logit", "Covariate cell logit parameters"),
    ("covariate_threshold", "Covariate threshold parameters"),
];

impl Heading {
    /// Every heading of a figure's document, which has none of a model's.
    pub fn of_a_plot() -> Vec<Heading> {
        PlotHeading::ALL.map(Heading::Plot).into()
    }

    /// Every heading of a model's document, the longer of two that begin alike first.
    pub fn all() -> Vec<Heading> {
        let mut out = vec![
            Heading::Model,
            Heading::Composition,
            Heading::Exposure,
            Heading::SubjectVariability,
            Heading::Variability,
            Heading::IndividualParameters,
            Heading::Component,
            Heading::DifferentialEquations,
            Heading::Inputs,
            Heading::Outputs,
            Heading::Covariates,
            Heading::Observe,
            Heading::PackageMetadata,
            Heading::Build,
        ];
        out.extend(Accessory::ALL.map(Heading::Accessory));
        out.extend(ROLES.iter().map(|(role, _)| Heading::Parameters(role)));
        out.extend(DECLARATIONS.iter().map(Heading::Declaration));
        out.sort_by_key(|h| std::cmp::Reverse(h.words().split_whitespace().count()));
        out
    }

    /// The heading's own words, as the formatter writes them.
    pub fn words(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Composition => "Composition",
            Self::Exposure => "Exposure",
            Self::Parameters(role) => ROLES
                .iter()
                .find(|(r, _)| *r == role)
                .map_or("Structural parameters", |(_, w)| w),
            Self::SubjectVariability => "Subject variability",
            Self::Variability => "Variability",
            Self::IndividualParameters => "Individual parameters",
            Self::Component => "Component",
            Self::DifferentialEquations => "Differential equations",
            Self::Inputs => "Inputs",
            Self::Outputs => "Outputs",
            Self::Covariates => "Covariates",
            Self::Observe => "Observe",
            Self::PackageMetadata => "Package metadata",
            Self::Declaration(d) => d.words,
            Self::Accessory(a) => a.words(),
            Self::Build => "Build",
            Self::Plot(p) => p.words(),
        }
    }

    /// Whether the heading may stand without the name it takes: a request about the model itself.
    pub fn id_is_optional(self) -> bool {
        matches!(self, Self::Accessory(a) if !a.is_recipe())
    }

    /// Whether the section is no part of the model.
    pub fn is_beside_the_model(self) -> bool {
        matches!(self, Self::Accessory(_) | Self::Build)
    }

    /// Whether the heading is followed by an id.
    pub fn takes_id(self) -> bool {
        match self {
            Self::Model
            | Self::Composition
            | Self::Exposure
            | Self::SubjectVariability
            | Self::Variability
            | Self::Component
            | Self::DifferentialEquations
            | Self::Accessory(_)
            | Self::Build
            | Self::Observe => true,
            Self::Parameters(_)
            | Self::IndividualParameters
            | Self::Inputs
            | Self::Outputs
            | Self::Covariates
            | Self::PackageMetadata => false,
            Self::Declaration(d) => d.id,
            Self::Plot(p) => !matches!(p, PlotHeading::FacetWrap | PlotHeading::FacetGrid),
        }
    }

    /// Whether the section's rows are a table of names, whose columns the formatter aligns.
    pub fn is_table(self) -> bool {
        matches!(
            self,
            Self::Parameters(_)
                | Self::SubjectVariability
                | Self::Variability
                | Self::IndividualParameters
                | Self::Inputs
                | Self::Outputs
                | Self::Covariates
                | Self::PackageMetadata
        )
    }
}

/// A phrase as it is compared: lower case, with `_`, `-` and runs of space as one space.
pub fn normal(text: &str) -> String {
    text.split(|c: char| c.is_whitespace() || c == '_' || c == '-')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// The grammar's word as a document writes it: `iv_bolus` is `IV bolus`.
pub fn phrase(word: &str) -> String {
    word.split('_')
        .map(|w| if w == "iv" { "IV" } else { w })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The grammar's field name as a row's key. A residual scale keeps its symbol (`sigma_prop`).
pub fn label(field: &str) -> String {
    if field.starts_with("sigma_") {
        return field.to_string();
    }
    let words = phrase(field);
    let mut chars = words.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => words,
    }
}

/// Whether `id` can be written without quotes: letters, digits, `_` and `.`, a letter or `_` first.
pub fn is_plain(id: &str) -> bool {
    let mut chars = id.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        && !matches!(id, "true" | "false")
}

/// `id` as a document writes it, in quotes where it is not plain.
pub fn quoted(id: &str) -> String {
    if is_plain(id) {
        id.to_string()
    } else {
        serde_json::Value::String(id.to_string()).to_string()
    }
}

/// How many single-character edits separate two words.
pub(crate) fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = diagonal + usize::from(ca != *cb);
            diagonal = row[j + 1];
            row[j + 1] = cost.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

/// The members of `known` nearest to `word`, close enough to be what was meant.
pub(crate) fn nearest<'k>(word: &str, known: impl IntoIterator<Item = &'k str>) -> Vec<String> {
    let folded = word.to_lowercase();
    let limit = (word.chars().count() / 3).clamp(1, 3);
    let mut close: Vec<(usize, &str)> = known
        .into_iter()
        .map(|k| (distance(&folded, &k.to_lowercase()), k))
        .filter(|(d, _)| *d <= limit)
        .collect();
    close.sort();
    close
        .into_iter()
        .take(3)
        .map(|(_, k)| k.to_string())
        .collect()
}
